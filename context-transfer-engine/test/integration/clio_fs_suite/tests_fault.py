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

import hashlib
import json
import os
import random
import re
import threading
import time

from cluster import REMOTE_COPIES, parallel, sh
from placement import blob_hash, page_owner, tag_of_ino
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


@test('unlink_then_node_power_loss', 'fault', min_nodes=2,
      redeploy_after=True, timeout=1800)
def t_unlink_node_power_loss(ctx):
  """#1657: files are unlinked, then one node loses power before it committed
  the change of its directory blocks, so their names come back with it. Their
  data must not have been purged meanwhile: every file is gone or intact.
  (UNSUP when no name comes back, as with replication: nothing was tested.)"""
  _unlink_node_power_loss(ctx, held_open=False)


@test('unlink_open_then_node_power_loss', 'fault', min_nodes=2,
      redeploy_after=True, timeout=1800)
def t_unlink_open_node_power_loss(ctx):
  """#1657: the same, but the files are open when they are unlinked and are
  closed long after the node came back: the purge must consider every node
  lost since the unlink, not since the close."""
  _unlink_node_power_loss(ctx, held_open=True)


def _unlink_node_power_loss(ctx, held_open):
  """Body of the two tests above. A stop file holds the purges until the node
  is back (they run within 20 ms otherwise; held_open: the open files do), and
  a new CLIO_TEST_BOOT_ID makes its restart a reboot."""
  cl, n = ctx.cl, len(ctx.hosts)
  stop = f'{cl.local_root}/purge_stop'
  boot, hold = ('CLIO_SUITE_PASS_CLIO_TEST_BOOT_ID',
                'CLIO_SUITE_PASS_CLIO_TEST_PURGE_STOP_FILE')
  saved = {k: os.environ.get(k) for k in (boot, hold)}
  os.environ[boot], os.environ[hold] = 'first', stop
  try:
    restart_cluster(ctx, crash=False)  # with the hooks
    root = f'{cl.mnt}/plu'
    ctx.ok(0, 'makedirs', path=root)
    files = []
    for d in range(16):  # enough directories to have blocks on every node
      ctx.ok(0, 'makedirs', path=f'{root}/d{d}')
      ctx.ok(0, 'makedirs', path=f'{root}/e{d}')
      for f in range(4):
        # Created in one directory and moved to another: an inode is created
        # on its name's node, and only a name on another node than its inode
        # can come back without it.
        p = f'{root}/e{(d + f) % 16}/f{d}.{f}'
        ctx.ok(0, 'write_file', path=f'{root}/d{d}/f{f}', size=8192,
               seed=d * 4 + f, fsync=True)
        files.append((f'{root}/d{d}/f{f}', p, d * 4 + f))
    for src, p, _ in files:
      ctx.ok(0, 'rename', src=src, dst=p)
    files = [(p, seed) for _, p, seed in files]
    # One more fsync commits the renames on every node.
    ctx.ok(0, 'write_file', path=f'{root}/last', size=4096, seed=1, fsync=True)
    handles = []
    if held_open:
      handles = [ctx.ok(0, 'open', path=p) for p, _ in files]
    else:
      parallel(lambda h: sh(h, f'touch {stop}'), cl.hosts)
      time.sleep(1)
    for p, _ in files:
      ctx.ok(0, 'unlink', path=p)
    victim = cl.hosts[-1]
    if not held_open:
      cl.close_agents()
    cl.kill_fuse(victim)
    cl.kill_runtime(victim)
    os.environ[boot] = 'second'
    cl.start_runtime(victim)
    ctx.check(cl.runtime_up(victim) is True, 'the victim did not restart')
    time.sleep(15)  # the survivors notice, the stand-in hands back
    if held_open:
      time.sleep(75)  # past PurgeDeathMarginMs (fs_purge.h)
      for h in handles:
        ctx.call(0, 'close', h=h)  # EIO for one the lost node served
      cl.close_agents()
    parallel(lambda h: sh(h, f'rm -f {stop}'), cl.hosts)
    time.sleep(15)  # held purges are decided
    ctx.check(cl.mount(victim) is True, 'the victim did not remount')
    # From the listings: a name whose inode is gone does not stat.
    listed = {f'{root}/e{d}/{name}' for d in range(16)
              for name in ctx.ok(n - 1, 'listdir', path=f'{root}/e{d}')}
    back, bad = 0, []
    for p, seed in files:
      if p not in listed:
        continue
      back += 1
      r = ctx.call(n - 1, 'verify_file', path=p, size=8192, seed=seed)
      if not r.get('ok') or not r['ret']['ok']:
        bad.append(p)
    ctx.metrics['names_back'] = back
    ctx.check(not bad, f'{len(bad)} of {back} names came back on a purged '
              f'file, e.g. {bad[:4]}')
    if back == 0:
      raise TestUnsupported('no name came back, so the hold was not tested')
  finally:
    parallel(lambda h: sh(h, f'rm -f {stop}'), cl.hosts)
    for k, v in saved.items():
      if v is None:
        os.environ.pop(k, None)
      else:
        os.environ[k] = v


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


def _await_creates(ctx, dirs, acked, timeout):
  """Wait until node 0 lists every acknowledged create.
  @return the ones still missing after `timeout` s"""
  t0 = time.time()
  while True:
    miss = _missing_creates(ctx, 0, dirs, acked)
    if not miss or time.time() - t0 > timeout:
      return miss
    time.sleep(3)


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
  "lost" if the first one fails.

  The home may die before the stand-in has caught up with the creates it
  missed. Then it must refuse those directories, not list fewer files (#1691),
  and all of them must be there once the home is back."""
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
    refused = [d for d in dirs if re.search(r'Errno (5|112)\]', str(
        ctx.call(0, 'listdir', path=ctx.p(d)).get('err')))]
    ctx.metrics['refused_dirs'] = len(refused)
    if refused and all(p.split('/')[-2] in refused for p in miss):
      _bring_back(ctx, home)
      miss = _await_creates(ctx, dirs, acked, 60)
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
  offset `after`. Returns True if it appeared within `timeout` seconds. Before
  it says no it looks on `host` itself: elsewhere the newest lines may not be
  visible yet (NFS)."""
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
  return rx.search(sh(host, f'tail -c +{after + 1} {path}')[1]) is not None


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


@test('restart_with_slow_handback_peers', 'fault', min_nodes=3,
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
  # In "/": the test's own directory has an owner too. Names that will do: one
  # in some thousand with 3 nodes, one in 100 with 5; with 4 none, as the owner
  # of "/" is in every pair.
  for k in range(1 << 15):
    cand = f'{ctx.cl.mnt}/slow_handback_{k}'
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
  r = ctx.verdict(n - 1 if victim != n - 1 else 0, path=p, size=1 * MiB,
                  seed=5)  # the file is longer than that
  ctx.check(r.get('ok') and not r['ret']['mismatch'],
            f'kept prefix damaged: {r.get("err") or r["ret"]["mismatch"]}')



def _sh_until(ctx, i, cmd, what, secs=90):
  """Run a shell command on node i until it succeeds (a failover is under
  way), or fail the test."""
  t0 = time.time()
  r = None
  while time.time() - t0 < secs:
    r = ctx.call(i, 'sh', cmd=f'timeout 60 {cmd}')
    if r.get('ok') and r['ret']['rc'] == 0:
      return r['ret']['out'].strip()
    time.sleep(2)
  ctx.check(False, f'{what} did not succeed within {secs} s: {r}')


def _check_link(ctx, i, path, size, seed, links, what):
  """The file under `path` is whole and has `links` names, seen from node i."""
  got = _sh_until(ctx, i, f'stat -c "%h %s" {path}', f'stat {path} {what}')
  ctx.note(f'{what}: node{i} sees "{got}" (links, size)')
  r = ctx.verdict(i, path=path, size=size, seed=seed)
  ctx.check(r.get('ok'), f'{what}: node{i} cannot read {path}: {r.get("err")}')
  v = r['ret']
  if v['mismatch']:  # the first one; how much of the file is gone?
    r = ctx.ok(i, 'sh', cmd=f"""python3 -c '
f = open("{path}", "rb")
print([k for k, b in enumerate(iter(lambda: f.read(1 << 20), b""))
       if not any(b)])'""")
    ctx.note(f'{what}: MiB that read as zeros: {r["out"]} {r["err"][-200:]}')
  ctx.check(got == f'{links} {size}' and not v['mismatch'],
            f'{path} {what}: links and size "{got}", want "{links} {size}"; '
            f'content mismatch: {v["mismatch"]}')


@test('link_survives_second_outage', 'fault', min_nodes=2,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_link_survives_second_outage(ctx):
  """A file's home goes down twice. During the first outage its stand-in
  serves the file with one name. The home returns and the file gets a second
  name there. In the second outage the first name is removed: the stand-in
  must count from the home's record, not from what it still had in memory,
  or it takes that name for the last one and empties the file."""
  n = len(ctx.hosts)
  size = 8 * MiB  # pages on every node: some have no copy at the home
  a, b = ctx.p('two_a'), ctx.p('two_b')
  ctx.ok(0, 'write_file', path=a, size=size, seed=11, fsync=True)
  home = inode_home(ctx, 0, a)
  ctx.check(home is not None and home < n, f'no home for {a}: {home}')
  s = (home + 1) % n
  ctx.note(f'home node{home}, stand-in node{s}')
  _take_down(ctx, home)
  _sh_until(ctx, s, f'chmod 640 {a}', 'chmod in the first outage')
  _bring_back(ctx, home)
  _sh_until(ctx, home, f'ln {a} {b}', 'link at the returned home')
  _check_link(ctx, home, b, size, 11, 2, 'between the outages')
  time.sleep(5)  # past any background work of the return
  _take_down(ctx, home)
  _sh_until(ctx, s, f'chmod 600 {b}', 'chmod in the second outage')
  _sh_until(ctx, s, f'rm {a}', 'removing the first name')
  time.sleep(5)  # the purge of a file taken for nameless
  r = ctx.ok(s, 'sh', cmd=f'timeout 60 stat -c "%h %s" {b}')
  ctx.note(f'in the second outage: node{s} sees "{r["out"].strip()}" '
           f'{r["err"].strip()}')
  _bring_back(ctx, home)
  for i in range(n):
    _check_link(ctx, i, b, size, 11, 1, 'after the home returned')


def _files_under_root(ctx, home, want, size):
  """Create synced files homed on `home`, each in a directory homed there too,
  directly under the mount's root: where `home` also homes "/", it needs no
  other node to look them up. Returns [(seed, path)]."""
  top, files = os.path.dirname(ctx.dir), []
  for k in range(200):
    if len(files) == want:
      break
    d = f'{top}/cut_{os.getpid()}_{k}'
    ctx.ok(home, 'sh', cmd=f'mkdir {d}')
    ctx.ok(home, 'write_file', path=f'{d}/f', size=size, seed=k, fsync=True)
    if (inode_home(ctx, home, f'{d}/f') == home and
        inode_home(ctx, home, d) == home):
      files.append((k, f'{d}/f'))
  ctx.check(len(files) == want, f'only {len(files)} files homed on {home}')
  return files


def _change_while_cut_off(ctx, v, how, path, handle, seed):
  """Change the file at its home v, which is cut off: its mode ('chmod'), or
  64 KiB of it, to what they are ('write', through the open handle). Whether
  that works there is noted, not required. A page is tried after the other:
  only those that v itself keeps can be written."""
  if how == 'chmod':
    r = ctx.ok(v, 'sh', cmd=f'timeout -s KILL 30 chmod 600 {path}')
    got = f'rc {r["rc"]} {r["err"].strip()[-150:]}'
  else:
    # A node that is cut off may refuse the fstat as well (#1788).
    st = ctx.call(v, 'fstat', h=handle)
    got = st.get('err')
    for off in range(0, st['ret']['size'] if st.get('ok') else 0, MiB):
      got = [off, ctx.call(v, 'fpwrite', h=handle, off=off, length=_SZ_STEP,
                           seed=seed).get('err'),
             ctx.call(v, 'fsync', h=handle).get('err')]
      if got[1:] == [None, None]:
        break
  ctx.note(f'{how} of {path} on the node cut off: {got}')


def _links_made_while_cut_off(ctx, cases):
  """Files homed on node 0, as "/" is, get a second name through another node
  while node 0 runs but is held dead by all. Once it is back, the first name
  is removed there; the second must keep the whole file, on every node.

  @param cases one (open, change) per file: is it open on node 0 all the
         time; how is it changed there during the cut, after the new name was
         made (_change_while_cut_off), or None
  """
  n, v, s = len(ctx.hosts), 0, 1
  size = 8 * MiB  # pages on every node: some have no copy at the home
  files = _files_under_root(ctx, v, len(cases), size)
  handles = {p: ctx.ok(v, 'open', path=p, flags='rw')
             for (_, p), (is_open, _) in zip(files, cases) if is_open}
  time.sleep(3)  # the writers' handles are closed at the home

  def meanwhile():
    for _, p in files:
      _sh_until(ctx, s, f'ln {p} {p}2', f'link of {p} at the stand-in')
      ctx.check(_sh_until(ctx, s, f'stat -c %h {p}2', 'stat') == '2',
                f'{p}2 has not 2 links at the stand-in')
    time.sleep(2)  # later by any node's clock
    for (seed, p), (_, how) in zip(files, cases):
      if how:
        _change_while_cut_off(ctx, v, how, p, handles.get(p), seed)

  _held_dead_and_back(ctx, v, meanwhile)
  for (_, p), case in zip(files, cases):
    links = _sh_until(ctx, v, f'stat -c %h {p}', f'stat of {p}')
    ctx.note(f'(open, change)={case}: node{v} counts {links} links after its '
             f'return')
    _sh_until(ctx, v, f'rm -f {p}', f'removing {p}')
  for h in handles.values():
    ctx.call(v, 'close', h=h)  # may report a write that failed in the cut
  time.sleep(5)  # the purge of a file taken for nameless
  bad = []

  def look(when):
    for (seed, p), case in zip(files, cases):
      for i in range(n):
        links = ctx.call(i, 'sh', cmd=f'timeout 60 stat -c %h {p}2')
        links = links['ret']['out'].strip() if links.get('ok') else links
        r = ctx.call(i, 'verify_file', path=f'{p}2', size=size, seed=seed)
        if links != '1' or not r.get('ok') or not r['ret']['ok']:
          bad.append(f'{when}: (open, change)={case} node{i}: links '
                     f'{links!r}, {r.get("err") or r["ret"]}')

  look('after the removal')
  # Again without what caches and memory still hold.
  restart_cluster(ctx, crash=True)
  look('after a restart of all nodes')
  ctx.check(not bad, f'files that still have a name are damaged: {bad}')
  ctx.ok(0, 'sh', cmd=f'rm -rf {os.path.dirname(ctx.dir)}/cut_{os.getpid()}_*',
         timeout=120)


@test('link_made_while_home_cut_off', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_link_made_while_home_cut_off(ctx):
  """#1676: a file is open at its home, which the others hold dead though it
  runs. A name made meanwhile must count once the home is back, or the home
  takes the old name for the last one and empties the file."""
  _links_made_while_cut_off(ctx, [(True, None)] * 2 + [(False, None)])


@test('link_made_and_home_changed_while_cut_off', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_link_made_and_home_changed_while_cut_off(ctx):
  """#1676: the same, but the home changes the file during the cut, after the
  name was made. Its record is then the newer one, and knows nothing of that
  name."""
  _links_made_while_cut_off(
      ctx, [(True, 'chmod'), (False, 'chmod'), (True, 'write')])


def _change_links_while_cut_off(ctx, v, changes, path, handle):
  """Change the links of a file at its home v, which is cut off: another name
  by path ('ln') or through the open handle ('link_open'), or its first name
  removed ('rm'). Notes which of them v accepts."""
  sh_cmd = {'ln': f'ln {path} {path}_ln', 'rm': f'rm -f {path}'}
  for how in changes:
    if how == 'link_open':
      got = ctx.call(v, how, h=handle, dst=f'{path}_open')
      got = 'accepted' if got.get('ok') else got.get('err')
    else:
      r = ctx.ok(v, 'sh', cmd=f'timeout -s KILL 30 {sh_cmd[how]}')
      got = 'accepted' if r['rc'] == 0 else f'rc {r["rc"]} {r["err"][-150:]}'
    ctx.note(f'{how} of {path} on the node cut off: {got}')


@test('links_changed_on_both_sides_of_a_cut', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1800, needs_replication=True)
def t_links_changed_on_both_sides_of_a_cut(ctx):
  """#1676: while a file's home is cut off, another node gives the file a
  second name, and the home changes its links as well, or tries to: a refused
  link is counted and taken back. Neither side's count is right then. Whatever
  the home makes of it, the file must stay whole until its last name goes."""
  cases = [('ln',), ('link_open',), ('rm',), ('ln', 'rm')]
  v, s, size = 0, 1, 8 * MiB
  files = _files_under_root(ctx, v, len(cases), size)
  handles = [ctx.ok(v, 'open', path=p, flags='rw') for _, p in files]
  time.sleep(3)

  def meanwhile():
    for _, p in files:
      _sh_until(ctx, s, f'ln {p} {p}2', f'link of {p} at the stand-in')
    time.sleep(2)  # later by any node's clock
    for (seed, p), changes, h in zip(files, cases, handles):
      _change_links_while_cut_off(ctx, v, changes, p, h)
      _change_while_cut_off(ctx, v, 'write', p, h, seed)

  _held_dead_and_back(ctx, v, meanwhile)
  for (_, p), changes in zip(files, cases):
    names = _sh_until(ctx, v, f'ls {os.path.dirname(p)}', 'listing').split()
    links = _sh_until(ctx, v, f'stat -c %h {p}2', f'stat of {p}2')
    ctx.note(f'{changes}: names {names}, node{v} counts {links} links')
    for name in names:
      if name != 'f2':
        _sh_until(ctx, v, f'rm -f {os.path.dirname(p)}/{name}', 'removal')
  for h in handles:
    ctx.call(v, 'close', h=h)
  time.sleep(5)  # the purge of a file taken for nameless
  bad = []

  def look(when):
    for (seed, p), changes in zip(files, cases):
      for i in range(len(ctx.hosts)):
        r = ctx.call(i, 'verify_file', path=f'{p}2', size=size, seed=seed)
        if not r.get('ok') or not r['ret']['ok']:
          bad.append(f'{when}: {changes} node{i}: {r.get("err") or r["ret"]}')

  look('after the removals')
  restart_cluster(ctx, crash=True)
  look('after a restart of all nodes')
  ctx.check(not bad, f'files that still have a name are damaged: {bad}')


# How long taking over a size takes there.
_TAKE_OVER_S = 20


def _wrong_bytes(ctx, i, path, seed, kept, size, fill='\\000'):
  """Read the file at `path` on node i: `kept` bytes of the pattern of `seed`,
  then `fill` (as tr takes it) up to `size`. Return what is wrong, or ''."""
  r = ctx.verdict(i, path=path, size=kept, seed=seed)  # the file is longer
  if not r.get('ok') or r['ret']['mismatch']:
    return f'node{i} {path}: {r.get("err") or r["ret"]["mismatch"]}'
  got = _sh_until(ctx, i, f"bash -c 'set -o pipefail; tail -c +{kept + 1} "
                  f"{path} | tr -cd \"{fill}\" | wc -c'", 'reading the end')
  if int(got) == size - kept:
    return ''
  return (f'node{i} {path}: {got} of the {size - kept} bytes after the first '
          f'{kept} are as expected')


def _append_while_taken_over(ctx, server, files, size, what):
  """Node `server` is about to take over the size of `files` from a record
  another node wrote, and is slow at it (test hook). Two nodes use the files
  meanwhile: one asks for the size, one appends 4 KiB a second later. The
  appends must survive. Returns the new size."""
  live = [i for i in range(len(ctx.hosts))
          if i == server or ctx.cl.runtime_up(ctx.hosts[i], timeout=5)]
  users = [i for i in live if i != server][:1] + [server]
  every = ' '.join(files)
  ask = f"bash -c 'for f in {every}; do stat -c %s $f & done; wait'"
  add = (f"bash -c 'sleep 1; for f in {every}; do "
         f"(head -c 4096 /dev/zero | tr \"\\0\" A >> $f || echo failed) & "
         f"done; wait'")

  def run(i, cmd):
    t0 = time.time()
    r = ctx.ok(i, 'sh', cmd=f'timeout 100 {cmd}', timeout=120)
    ctx.check(r['rc'] == 0 and 'failed' not in r['out'],
              f'{what}, node{i}: {r}')
    return time.time() - t0

  took = parallel(lambda a: run(*a), [(users[0], ask), (users[1], add)])
  for t in took:
    if isinstance(t, Exception):
      raise t
  ctx.note(f'{what}: asking took {took[0]:.1f} s, appending {took[1]:.1f} s')
  time.sleep(_TAKE_OVER_S + 2)  # a size set late has been set by now
  want = size + 4096
  bad = {}
  for i in live:
    got = _sh_until(ctx, i, f'stat -c %s {every}', f'stat {what}').split()
    if got != [str(want)] * len(files):
      bad[f'node{i}'] = got
  ctx.check(not bad, f'{what}: sizes {bad}, want {want}: an append '
                     f'used an old size or was cut off')
  ctx.check(max(took) >= 5, f'{what}: nothing waited for the test hook')
  return want


@test('append_while_size_taken_over', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1500, needs_replication=True)
def t_append_while_size_taken_over(ctx):
  """A stand-in takes a file's size over from the record its home wrote,
  while a second operation extends the file. It is the second outage, and the
  stand-in still has the files open since the first one. The second operation
  must wait: if it does not, its extension is acknowledged and then cut off
  (#1678). (A home that restarts takes such sizes over before it serves.)"""
  home = len(ctx.hosts) - 1
  s = 0  # the next node: the stand-in
  seeds = {p: k for k, p in _files_homed_on(ctx, home, want=4)[:4]}
  files = list(seeds)
  every = ' '.join(files)
  _down_and_dead(ctx, home)
  held = [ctx.ok(s, 'open', path=p, flags='rw', timeout=120) for p in files]
  _sh_until(ctx, s, f'truncate -s 16384 {every}', 'truncate in the outage')
  _sh_until(ctx, s, f'sync {every}', 'sync in the outage')
  try:
    _bring_back(ctx, home)
    _sh_until(ctx, home, f'truncate -s 8192 {every}', 'truncate at the home')
    _sh_until(ctx, home, f'sync {every}', 'sync at the home')
    time.sleep(5)  # copied to the stand-in
    ctx.cl.delay_reconcile(ctx.hosts[s], _TAKE_OVER_S * 1000)
    _down_and_dead(ctx, home)
    size = _append_while_taken_over(ctx, s, files, 8192, 'at the stand-in')
  finally:
    ctx.cl.delay_reconcile(ctx.hosts[s], 0)
  for h in held:
    ctx.ok(s, 'close', h=h)
  _bring_back(ctx, home)
  for i in range(len(ctx.hosts)):
    got = _sh_until(ctx, i, f'stat -c %s {every}', 'stat at the end').split()
    ctx.check(got == [str(size)] * len(files),
              f'after the home returned, node{i}: sizes {got}, want {size}')
    bad = [b for b in (_wrong_bytes(ctx, i, p, k, 8192, size, 'A')
                       for p, k in seeds.items()) if b]
    ctx.check(not bad, f'contents after the home returned: {bad}')


@test('names_survive_second_outage', 'fault', min_nodes=2,
      redeploy_after=True, timeout=1500, needs_replication=True)
def t_names_survive_second_outage(ctx):
  """A node goes down twice. Its stand-in serves the directories homed there
  and keeps them in memory; between the outages names are added and removed
  at the returned home. In the second outage the stand-in must list the
  directories as the home left them, and add to them, not to its old copy."""
  n = len(ctx.hosts)
  home, s = n - 1, 0
  dirs = [ctx.p(f'names_{k}') for k in range(8 * n)]  # some homed on `home`
  each = ' '.join(dirs)

  def sh_all(i, body, what):
    _sh_until(ctx, i, f"bash -c 'for d in {each}; do {body} || exit 1; done'",
              what)

  sh_all(0, 'mkdir -p $d && echo 0 > $d/base', 'creating the directories')
  _take_down(ctx, home)
  sh_all(s, 'echo 1 > $d/first', 'creating in the first outage')
  _bring_back(ctx, home)
  sh_all(home, 'echo 2 > $d/between && rm -f $d/first', 'between the outages')
  time.sleep(5)  # past any background work of the return
  _take_down(ctx, home)

  def check(i, want, what):
    bad = {}
    for d in dirs:
      got = _sh_until(ctx, i, f'ls {d}', f'ls {what}').split()
      if sorted(got) != sorted(want):
        bad[os.path.basename(d)] = got
    ctx.check(not bad, f'{what}, node{i}: {len(bad)} of {len(dirs)} '
                       f'directories do not hold {want}: {str(bad)[:300]}')

  check(s, ['base', 'between'], 'in the second outage')
  sh_all(s, 'echo 3 > $d/second', 'creating in the second outage')
  _bring_back(ctx, home)
  for i in range(n):
    check(i, ['base', 'between', 'second'], 'after the home returned')


@test('root_survives_lost_store', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1800, needs_replication=True)
def t_root_survives_lost_store(ctx):
  """Each node in turn (one of them homes "/") loses its store and starts
  empty: with the others up, and then with the whole cluster starting and
  the others not answering at first. "/" must keep its mode and its entries:
  a node that finds no record of it must not create a new one."""
  cl, n = ctx.cl, len(ctx.hosts)
  names = [f'{cl.mnt}/root_{k}' for k in range(24)]

  def setup():
    # A new cluster each time: only one store at a time is ever lost.
    cl.down(graceful=False)
    ok, msg = cl.up()
    ctx.check(ok, f'redeploy: {msg}')
    _sh_until(ctx, 0, f'mkdir -p {" ".join(names)} && chmod 750 {cl.mnt} && '
                      f'sync', 'setting up "/"')

  def check(what):
    for i in range(n):
      got = _sh_until(ctx, i, f"bash -c 'stat -c %a {cl.mnt} && ls {cl.mnt} "
                              f"| grep -c root_'", f'"/" {what}')
      ctx.check(got.split() == ['750', str(len(names))],
                f'"/" {what}, node{i}: mode and entries {got.split()}, '
                f'want 750 and {len(names)}')

  try:
    for v in range(n):
      vh = ctx.hosts[v]
      setup()
      _take_down(ctx, v)
      time.sleep(25)  # the failover
      t0 = time.time()
      cl.start_runtime(vh, fresh=True)
      ctx.check(cl.runtime_up(vh), f'{vh} did not start empty')
      time.sleep(3)
      ctx.check(cl.mount(vh), f'{vh} did not mount after starting empty')
      cl.agents.pop(vh, None)
      ctx.note(f'node{v} lost its store: mounted {time.time() - t0:.0f} s '
               f'after its start')
      check(f'after node{v} lost its store')
    for v in range(n):
      vh = ctx.hosts[v]
      setup()
      cl.close_agents()
      parallel(cl.kill_fuse, cl.hosts)
      parallel(cl.kill_runtime, cl.hosts)
      cl.silence_peers(vh, True)
      parallel(lambda h, vh=vh: cl.start_runtime(h, fresh=h == vh), cl.hosts)
      time.sleep(60)
      cl.silence_peers(vh, False)
      ups = parallel(cl.runtime_up, cl.hosts)
      ctx.check(all(u is True for u in ups), f'cluster start: {ups}')
      ms = parallel(cl.mount, cl.hosts)
      ctx.check(all(x is True for x in ms), f'cluster mount: {ms}')
      check(f'after a cluster start with node{v} empty')
  finally:
    for h in ctx.hosts:
      cl.silence_peers(h, False)
    ctx.call(0, 'makedirs', path=ctx.dir)


def _cut_off_and_heal(ctx, h, cuts=None, meanwhile=None):
  """Node h and `cuts` (half of its peers if None) cannot reach each other
  until they hold it dead; then they can again. Return the peers' numbers.
  meanwhile() is called before the link is back.
  (A node acts on having been held dead only once half of its peers say so.)"""
  cl, n = ctx.cl, len(ctx.hosts)
  # Half of the peers: they fail it over.
  cuts = list(range(2, 2 + n // 2)) if cuts is None else cuts
  logs = {c: _log_size(ctx, ctx.hosts[c]) for c in cuts}
  cl.partition(ctx.hosts[h], cuts)
  for c in cuts:
    cl.partition(ctx.hosts[c], [h])
  try:
    for c in cuts:
      ctx.check(_await_log(ctx, ctx.hosts[c],
                           rf'Node {h} \(.*marked as DEAD', logs[c], 120),
                f'node{c} never held node{h} dead')
    if meanwhile:
      meanwhile()
  finally:
    cl.heal(ctx.hosts[h])
    for c in cuts:
      cl.heal(ctx.hosts[c])
  return cuts


@test('rejoined_home_tells_lease_holders', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_rejoined_home_tells_lease_holders(ctx):
  """A node that homes directories and half of its peers cannot reach each
  other, hold each other dead, then meet again. The home never stopped; told
  that it was held dead, it drops its blocks and loads them again. The one
  node that could always reach it saw nothing of this and trusts its
  cached copies: it must still be told of every change."""
  n = len(ctx.hosts)
  dirs = [ctx.p(f'rej_{k}') for k in range(8 * n)]
  _sh_until(ctx, 0, f'mkdir -p {" ".join(dirs)}', 'setup')
  h, reader = 0, 1
  mark = _log_size(ctx, ctx.hosts[h])
  cuts = _cut_off_and_heal(ctx, h)
  # From when the home knows them alive again: until then it also serves
  # the directories homed there.
  t0 = time.time()
  while time.time() - t0 < 60:
    for d in dirs:  # keep the reader's copies and leases fresh
      ctx.ok(reader, 'listdir', path=d)
    if all(_await_log(ctx, ctx.hosts[h], rf'node {c} rejoined', mark, 1)
           for c in cuts):
      break
  late, k = [], 0
  t0 = time.time()
  while time.time() - t0 < 45:
    for d in dirs:
      r = ctx.ok(h, 'sh', cmd=f'mkdir {d}/x{k}')
      ctx.check(r['rc'] == 0, f'round {k}: mkdir fails: {r["err"]}')
    t1 = time.time()
    todo = set(dirs)
    while todo and time.time() - t1 < 20:
      todo -= {d for d in todo
               if f'x{k}' in ctx.ok(reader, 'listdir', path=d)}
    waited = time.time() - t1
    if waited > 3:
      late.append((k, round(waited, 1), len(todo)))
      for d in sorted(todo):
        seen = [f'x{k}' in ctx.ok(i, 'listdir', path=d) for i in range(n)]
        ctx.note(f'round {k}, ended {time.time():.1f}: {d} (inode '
                 f'{ctx.ok(h, "stat", path=d)["ino"]}): x{k} seen by node: '
                 f'{seen}')
    k += 1
  ctx.metrics['rounds'] = k
  ctx.check(_await_log(ctx, ctx.hosts[h], 'rejoin notice', mark, 1),
            f'node{h} was never told that it had been held dead')
  ctx.check(not late, f'node{reader} saw new names late (round, seconds, '
                      f'directories never seen): {late[:5]}')


@test('metadata_stalls_in_outage', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1500, needs_replication=True)
def t_metadata_stalls_in_outage(ctx):
  """One node is killed and comes back while every other node keeps doing
  metadata operations: how long they stall, and which fail. The numbers are
  the notes; an operation must not take OP_DEADLINE."""
  n = len(ctx.hosts)
  victim = n - 1
  dirs = [ctx.p(f'st_{k}') for k in range(16 * n)]  # homed on every node
  _sh_until(ctx, 0, "bash -c 'for d in " + ' '.join(dirs) +
            "; do mkdir -p $d && echo 1 > $d/old || exit 1; done'", 'setup')
  t0, marks = time.time(), {}

  def killer(_):
    time.sleep(10)
    marks['killed'] = time.time()
    _take_down(ctx, victim)
    time.sleep(60)
    marks['returned'] = time.time()
    _bring_back(ctx, victim)

  probe = lambda i: ctx.ok(i, 'op_stalls', dirs=dirs, tag=f'n{i}', secs=130,
                           timeout=400)
  outs = parallel(lambda f: f[0](f[1]),
                  [(probe, i) for i in range(n - 1)] + [(killer, 0)])
  for o in outs:
    if isinstance(o, Exception):
      raise o
  worst = 0.0
  for kind in outs[0]:
    slow = [x for o in outs[:-1] for x in o[kind]['slow']]
    count = sum(o[kind]['n'] for o in outs[:-1])
    for name, lo, hi in (('before', t0, marks['killed']),
                         ('outage', marks['killed'], marks['returned']),
                         ('after return', marks['returned'], 1e12)):
      s = [x for x in slow if lo <= x[0] < hi]
      errs = sorted({x[2] for x in s if x[2]})
      longest = max((x[1] for x in s), default=0.0)
      worst = max(worst, longest)
      ctx.note(f'{kind}, {name}: {len(s)} slow or failed (of {count} in '
               f'all), longest {longest:.0f} ms, over 1 s: '
               f'{sum(x[1] >= 1000 for x in s)}, failed: '
               f'{sum(bool(x[2]) for x in s)} {errs}')
      bad = sorted({x[3] for x in s if x[2]})
      if bad:
        ctx.note(f'{kind}, {name}: failed in {len(bad)} directories {bad}, '
                 f'from {min(x[0] for x in s if x[2]) - marks["killed"]:.1f} '
                 f'to {max(x[0] for x in s if x[2]) - marks["killed"]:.1f} s '
                 f'after the kill, each after (ms) '
                 f'{sorted({round(x[1]) for x in s if x[2]})[:12]}')
  # Names only their own thread uses. An operation in flight at the kill may
  # have been applied, its reply lost, and be sent again: EEXIST for a create,
  # ENOENT for an unlink, after waiting for the failover (#1683). Any other
  # ENOENT while the node is down: a node did not see a create that succeeded.
  # A few errors after the return are a known defect (#1683: make the cap 0
  # with its fix).
  own = [x for o in outs[:-1] for k in ('create', 'unlink')
         for x in o[k]['slow'] if x[2]]
  resent = [x for x in own if x[2] in ('EEXIST', 'ENOENT') and x[1] > 5000
            and 0 <= x[0] - marks['killed'] < 5]
  gone = [x for x in own if x[2] == 'ENOENT' and x[0] < marks['returned']
          and x not in resent]
  after = [x for x in own if x[0] >= marks['returned']]
  ctx.note(f'create and unlink errors for private names: {len(own)}; sent '
           f'again at the kill: {len(resent)}; other ENOENT before the '
           f'return: {len(gone)}; any after it: {len(after)}')
  ctx.check(not gone, f'{len(gone)} ENOENT for files that their own thread '
                      f'had just made: {gone[:5]}')
  ctx.check(not after, f'{len(after)} creates and unlinks failed after '
                             f'the node returned: {after[:5]}')
  ctx.check(worst < OP_DEADLINE * 1000, f'an operation took {worst:.0f} ms')


@test('standin_reloads_in_use', 'fault', min_nodes=3, redeploy_after=True,
      timeout=900, needs_replication=True)
def t_standin_reloads_in_use(ctx):
  """While one node is down, the others behave as if peers were declared dead
  all the time (test hook), so what they serve for it goes stale between any
  two uses, also within one operation. Every operation must finish: one that
  waited for a directory block it held itself never did (#1678)."""
  n = len(ctx.hosts)
  victim = n - 1
  dirs = [ctx.p(f'sr_{k}') for k in range(16 * n)]  # homed on every node
  _sh_until(ctx, 0, "bash -c 'for d in " + ' '.join(dirs) +
            "; do mkdir -p $d && echo 1 > $d/old || exit 1; done'", 'setup')
  _take_down(ctx, victim)
  time.sleep(45)  # declared dead; stand-ins serve its directories
  try:
    for h in ctx.hosts[:victim]:
      ctx.cl.keep_losing_peers(h, True)
    outs = parallel(
        lambda i: ctx.ok(i, 'op_stalls', dirs=dirs, tag=f'n{i}', secs=30,
                         timeout=240), list(range(victim)))
  finally:
    for h in ctx.hosts[:victim]:
      ctx.cl.keep_losing_peers(h, False)
  for o in outs:
    if isinstance(o, Exception):
      raise o
  for kind in outs[0]:
    slow = [x for o in outs for x in o[kind]['slow']]
    bad = [x for x in slow if x[2]]
    ctx.note(f'{kind}: {sum(o[kind]["n"] for o in outs)} in all, longest '
             f'{max((x[1] for x in slow), default=0.0):.0f} ms, '
             f'failed: {len(bad)}')
    ctx.check(not bad, f'{kind} failed: {bad[:5]}')
  _bring_back(ctx, victim)


@test('fsync_while_inodes_reload', 'fault', min_nodes=3, redeploy_after=True,
      timeout=900, needs_replication=True)
def t_fsync_while_inodes_reload(ctx):
  """As standin_reloads_in_use, for file sizes: while the stand-in reloads
  the inodes it serves between any two uses, every node appends to files of
  its own and fsyncs. No operation may fail, no stat may miss what was
  fsynced, and all of it must be there once the home has returned: a size
  change or fsync that met a reload was lost (#1678)."""
  blk, n = 4096, len(ctx.hosts)
  victim = n - 1
  files = [p for _, p in _files_homed_on(ctx, victim, want=4 * victim)]
  files = files[:4 * victim]
  _take_down(ctx, victim)
  time.sleep(45)  # declared dead; its stand-in serves these files
  try:
    for h in ctx.hosts[:victim]:
      ctx.cl.keep_losing_peers(h, True)
    outs = parallel(
        lambda i: ctx.ok(i, 'grow_and_fsync', own=files[4 * i:4 * i + 4],
                         others=files, secs=40, blk=blk, timeout=240),
        list(range(victim)))
  finally:
    for h in ctx.hosts[:victim]:
      ctx.cl.keep_losing_peers(h, False)
  for o in outs:
    if isinstance(o, Exception):
      raise o
  synced = {p: k for o in outs for p, k in o['synced'].items()}
  errs = sorted(e for o in outs for e in o['errs'])
  ctx.note(f'{sum(synced.values())} fsyncs, {sum(o["stats"] for o in outs)} '
           f'stats, {len(errs)} errors')
  _bring_back(ctx, victim)
  short = []
  for p, k in synced.items():
    want = hashlib.sha256()
    for b in range(k):
      want.update(bytes([b % 251 + 1]) * blk)
    got = _sh_until(ctx, victim, f"bash -c 'stat -c %s {p} && head -c "
                    f"{k * blk} {p} | sha256sum'", 'read back').split()
    if int(got[0]) < k * blk or got[1] != want.hexdigest():
      short.append([os.path.basename(os.path.dirname(p)), int(got[0]), k * blk])
  ctx.check(not errs, f'{len(errs)} operations failed or saw too little: '
                      f'{errs[:5]}')
  ctx.check(not short, f'{len(short)} of {len(synced)} files lost fsynced '
                       f'bytes (name, size, fsynced): {short[:5]}')


def _held_dead_and_back(ctx, v, meanwhile=None):
  """Node `v` is cut off from all others until they hold it dead,
  though it runs, then they hear from it again; returns once `v` has been told
  and has dropped what it holds as a home. (All of them: where any other node
  still hears it, too few may miss it for a stand-in to take over.)
  meanwhile() is called while they hold it dead.
  @return when they could reach each other again (time.time())"""
  vh = ctx.hosts[v]
  mark = _log_size(ctx, vh)
  _cut_off_and_heal(ctx, v, [i for i in range(len(ctx.hosts)) if i != v],
                    meanwhile)
  healed = time.time()
  # The home looks for the notice when it next loads a directory block.
  told, t0 = False, time.time()
  while not told and time.time() - t0 < 120:
    ctx.call(v, 'sh', cmd=f'ls {ctx.p("none")}_{int(time.time())}')
    told = _await_log(ctx, vh, r'a peer held this node dead \(rejoin '
                               r'notice\)', mark, 2)
  ctx.check(told, f'node{v} was not told that it had been held dead')
  with open(ctx.cl.log_path(vh, 'runtime'), 'rb') as f:
    f.seek(mark)
    ctx.note(re.search(r'dropped \d+ home [^\x1b\n]*', f.read().decode(
        errors='replace'))[0])
  return healed


def _fsync_after_return(ctx, v, path, healed, limit=10):
  """fsync `path` on node v, which was cut off from the others until
  `healed`. Until v has withdrawn its own verdicts on them, an fsync may
  report EIO although nothing is lost (#1764): accepted once, and only within
  `limit` seconds of `healed`. The next one must succeed."""
  after = time.time() - healed
  r = ctx.ok(v, 'sh', cmd=f'LC_ALL=C sync {path}')
  if r['rc'] == 0:
    return
  ctx.check(after < limit and 'error syncing' in r['err'] and
            'Input/output error' in r['err'],
            f'fsync of {path}, {after:.1f} s after the return: {r}')
  ctx.note(f'fsync of {path} gave EIO {after:.1f} s after the return (#1764)')
  r = ctx.ok(v, 'sh', cmd=f'LC_ALL=C sync {path}')
  ctx.check(r['rc'] == 0, f'second fsync of {path}: {r}')


_FSYNC_LATER = """
import os, sys, threading, time
base, done, count, size = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:])
fds = []
for k in range(count):
  fds.append(os.open(f'{base}_{k}', os.O_CREAT | os.O_RDWR, 0o644))
  os.write(fds[-1], bytes([65 + k % 26]) * size)
open(done + '.ready', 'w').close()
while not os.path.exists(done + '.go'):
  time.sleep(0.01)
t0, lines = time.time(), []
def sync(k):  # each on its own: one that waits must not hold up the next
  time.sleep(0.1 * k)
  at, rc = time.time(), 0
  try:
    os.fsync(fds[k])
  except OSError as e:
    rc = e.errno
  lines.append(f'{k} {rc} {at - t0:.2f} {time.time() - at:.2f}')
threads = [threading.Thread(target=sync, args=(k,)) for k in range(count)]
for t in threads: t.start()
for t in threads: t.join()
with open(done + '.part', 'w') as out:
  print(*lines, sep=chr(10), file=out)
os.rename(done + '.part', done + '.end')
"""


@test('fsync_right_after_return', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_fsync_right_after_return(ctx):
  """#1764: a node with open files and unsynced writes is cut off from all
  others, which hold it dead as it holds them, and the link comes back. No
  node went down and nothing is lost, so every fsync from then on succeeds,
  the first one included, and the bytes are there when that node is gone."""
  n, count, size = len(ctx.hosts), 40, 256 * 1024
  v = n - 1
  vh, base = ctx.hosts[v], ctx.p('later')
  done = f'{ctx.cl.local_root}/fsync_later'
  ctx.ok(v, 'sh', cmd=f'rm -f {done}.*')
  ctx.ok(v, 'sh', cmd=f"cat > {done}.py << 'END'\n{_FSYNC_LATER}END")
  ctx.ok(v, 'sh', cmd=f'setsid nohup python3 {done}.py '
                      f'{base} {done} {count} {size} > {done}.log 2>&1 '
                      f'< /dev/null &')
  _sh_until(ctx, v, f'ls {done}.ready', 'the writes')
  mark = _log_size(ctx, vh)

  def held_both_ways():
    for i in range(n - 1):
      ctx.check(_await_log(ctx, vh, rf'Node {i} \(.*marked as DEAD', mark, 120),
                f'node{v} never held node{i} dead: nothing was tested')

  _cut_off_and_heal(ctx, v, list(range(n - 1)), held_both_ways)
  ctx.ok(v, 'sh', cmd=f'touch {done}.go')
  lines = _sh_until(ctx, v, f'cat {done}.end', 'the fsyncs', 300).splitlines()
  got = [(int(k), int(rc), float(at), float(took))
         for k, rc, at, took in (x.split() for x in lines)]
  failed = [(k, rc, at) for k, rc, at, _ in got if rc != 0]
  ctx.note(f'{len(got)} fsyncs, {len(failed)} failed; the longest took '
           f'{max(g[3] for g in got)} s, the last started after '
           f'{max(g[2] for g in got)} s')
  _take_down(ctx, v)
  time.sleep(45)  # declared dead; its stand-in serves these files
  bad = []
  for k in range(count):
    r = _sh_until(ctx, 0, f"sh -c 'stat -c %s {base}_{k}; tr -d "
                  f"{chr(65 + k % 26)} < {base}_{k} | wc -c'", 'reading')
    if r.split() != [str(size), '0']:
      bad.append(f'{base}_{k}: size and wrong bytes {r.split()}')
  _bring_back(ctx, v)
  ctx.check(not bad, f'contents after the fsyncs: {bad}')
  ctx.check(len(got) == count and not failed,
            f'fsyncs that failed (file, errno, s after the return): {failed}')


def _pages_read(ctx, i, handle, pages, seed):
  """Read an open file page by page, not from the kernel's cache.
  @return per page 'data' (as written), 'zeros', 'wrong' or the error"""
  ctx.ok(i, 'forget_pages', h=handle)
  got = []
  for k in range(pages):
    r = ctx.call(i, 'fpread_verify', h=handle, off=k * MiB, length=MiB,
                 seed=seed)
    if not r.get('ok'):
      got.append(str(r.get('err')).split(':', maxsplit=1)[0])
    elif r['ret'] is None:
      got.append('data')
    else:
      got.append('zeros' if r['ret'].get('got_is_zero') else 'wrong')
  return got


@test('deleted_pages_are_not_holes', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1800, needs_replication=True)
def t_deleted_pages_are_not_holes(ctx):
  """#1766: files open at their home, which is cut off, lose their last name
  through another node, which deletes their pages. A read through a handle must
  then give the data or an error, during the cut and after it, also once the
  nodes with the deleted pages were restarted. Zeros only from the hole that
  the files have at their end."""
  v, s, pages, hole = 0, 1, 8, 2
  files = _files_under_root(ctx, v, 3, pages * MiB)
  _, rewritten = files.pop()
  handles = [ctx.ok(v, 'open', path=p, flags='rw') for _, p in files]
  for h in handles:
    ctx.ok(v, 'ftruncate', h=h, size=(pages + hole) * MiB)
    ctx.ok(v, 'fsync', h=h)
  other = ctx.ok(s, 'open', path=files[0][1], flags='r')
  bad, refused = [], 0

  def look(when):
    nonlocal refused
    opens = [(v, h, seed) for (seed, _), h in zip(files, handles)]
    if other is not None:
      opens.append((s, other, files[0][0]))
    for i, h, seed in opens:
      got = _pages_read(ctx, i, h, pages + hole, seed)
      ctx.note(f'{when}, file {seed} on node{i}: {got}')
      refused += got[:pages].count('ESTALE')
      if 'zeros' in got[:pages] or 'wrong' in got:
        bad.append(f'{when}, file {seed} on node{i}: {got}')

  look('before')
  ctx.check(not bad and not refused, f'the test itself: {bad}')

  def meanwhile():
    # Written again, while the cut-off node, which holds copies of some of the
    # pages, misses it; then deleted.
    ctx.ok(s, 'write_file', path=rewritten, size=pages * MiB, seed=99,
           fsync=True)
    ctx.note(f'copy lists during the cut: {ctx.cl.copy_lists(ctx.hosts[s])}')
    _sh_until(ctx, s, f'rm {rewritten}', f'removing {rewritten}')
    for _, p in files:
      _sh_until(ctx, s, f'rm {p}', f'removing {p} at the stand-in')
    time.sleep(5)  # the purge runs in the background
    look('during the cut')

  _held_dead_and_back(ctx, v, meanwhile)
  time.sleep(10)
  look('after the cut')
  _await_no_missed(ctx, 150)  # the deleted pages' copies are dealt with
  ctx.call(s, 'close', h=other)
  other = None
  for i in range(1, len(ctx.hosts)):
    _restart_one(ctx, i)
  look('after a restart of the other nodes')
  # A cut inside a deleted page must not make it a page of zeros.
  for (seed, _), h in zip(files, handles):
    got = _pages_read(ctx, v, h, pages, seed)
    if 'ESTALE' in got[1:]:
      k = got.index('ESTALE', 1)
      t = ctx.call(v, 'ftruncate', h=h, size=k * MiB + MiB // 2)
      ctx.ok(v, 'forget_pages', h=h)
      r = ctx.call(v, 'fpread_verify', h=h, off=k * MiB, length=MiB // 2,
                   seed=seed)
      ctx.note(f'file {seed} cut inside the deleted page {k}: {t}, then {r}')
      if r.get('ok') and r['ret'] is not None:
        bad.append(f'file {seed}, page {k} after a cut inside it: {r}')
  # A file made now is not taken for a deleted one.
  p = ctx.p('new')
  ctx.ok(s, 'sh', cmd=f'truncate -s {3 * MiB} {p}')
  z = ctx.ok(v, 'sh', cmd=f'cmp -n {3 * MiB} {p} /dev/zero')
  ctx.check(z['rc'] == 0, f'the hole of a new file: {z}')
  for (_, p), h in zip(files, handles):
    ctx.call(v, 'close', h=h)
    if ctx.call(v, 'exists', path=p).get('ret') is not False:
      bad.append(f'{p} is back')
  ctx.check(not bad, '; '.join(bad))
  ctx.check(refused, 'no read met a deleted page: nothing was tested')


@test('hole_unknown_while_owner_down', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_hole_unknown_while_owner_down(ctx):
  """#1766: a page is missing, and the mark of a deleted file with the same id
  belongs to an earlier file. With the page's owner up it is a hole. With the
  owner down its stand-in cannot know: an error, not zeros."""
  v, s, pages = 0, 1, 8
  files = _files_under_root(ctx, v, 2, pages * MiB)
  handles = [ctx.ok(v, 'open', path=p, flags='rw') for _, p in files]
  for h in handles:
    ctx.ok(v, 'fsync', h=h)
  inos = [ctx.ok(v, 'fstat', h=h)['ino'] for h in handles]

  def meanwhile():
    for _, p in files:
      _sh_until(ctx, s, f'rm {p}', f'removing {p} at the stand-in')
    time.sleep(5)  # the purge runs in the background

  for h in ctx.hosts:
    ctx.cl.mark_other_birth(h, True)
  try:
    _held_dead_and_back(ctx, v, meanwhile)
    time.sleep(10)
  finally:
    for h in ctx.hosts:
      ctx.cl.mark_other_birth(h, False)
  up = [_pages_read(ctx, v, h, pages, seed)
        for (seed, _), h in zip(files, handles)]
  ctx.note(f'all nodes up: {up}')
  holes = [(f, k) for f, got in enumerate(up) for k, g in enumerate(got)
           if g == 'zeros']
  if all(g == 'ESTALE' for got in up for g in got):
    # The home knows that the files are deleted, and refuses the reads before
    # any page is asked for: safe, but the marks were not tested.
    raise TestUnsupported('every read was refused: the pages were not asked for')
  ctx.check(holes, 'no hole seen: the test itself')
  down = page_owner(inos[holes[0][0]], holes[0][1], len(ctx.hosts))
  ctx.check(down != v, f'node{v} was asked for a page it did not delete')
  mine = [(f, k) for f, k in holes
          if page_owner(inos[f], k, len(ctx.hosts)) == down]
  _take_down(ctx, down)
  time.sleep(45)  # declared dead; its stand-in answers for its pages
  after = [_pages_read(ctx, v, h, pages, seed)
           for (seed, _), h in zip(files, handles)]
  ctx.note(f'node{down} down, it owns {mine}: {after}')
  wrong = [(f, k, after[f][k]) for f, k in mine if after[f][k] in
           ('zeros', 'data', 'wrong')]
  ctx.check(not wrong, f'(file, page, read) without an error: {wrong}')


@test('truncate_over_false_death', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_truncate_over_false_death(ctx):
  """#1742: a truncate (by path, no open handle) is under way at the file's
  home while the other nodes hold that node dead, though it runs, and it
  returns. The home then reloads what it holds. The truncate, and an fsync
  after it, succeed; so when the home really goes down, its stand-in must
  show the new size, not the one before the truncate."""
  n, old = len(ctx.hosts), 3 * MiB
  v = n - 1
  vh = ctx.hosts[v]
  files = [p for _, p in _files_homed_on(ctx, v, want=2)][:2]
  want = dict(zip(files, (4096, 5 * MiB)))  # one shrinks, one grows
  for p in files:
    ctx.ok(v, 'write_file', path=p, size=old, seed=7, fsync=True)
  time.sleep(3)  # their handles are closed at the home
  done = f'{ctx.cl.local_root}/truncated'
  ctx.ok(v, 'sh', cmd=f'rm -f {done}.*')
  ctx.cl.hold_creates(vh, 'resized')
  try:
    for k, (p, size) in enumerate(want.items()):
      # truncate(2): the command of that name opens the file, and a home
      # doesn't drop an inode that is open.
      py = f'import os; os.truncate("{p}", {size})'
      ctx.ok(v, 'sh', cmd=f"setsid nohup bash -c \"python3 -c '"
                          + py.replace('"', '\\"') +
                          f"'; echo \\$? > {done}.{k}\" > /dev/null 2>&1 "
                          f"< /dev/null &")
    time.sleep(3)
    early = ctx.ok(v, 'sh', cmd=f'ls {done}.*')
    ctx.check(early['rc'] != 0, f'a truncate was not held: {early}')
    healed = _held_dead_and_back(ctx, v)
  finally:
    ctx.cl.hold_creates(vh, None)
  for k, p in enumerate(files):
    rc = _sh_until(ctx, v, f'cat {done}.{k}', f'truncate of {p}')
    ctx.check(rc == '0', f'truncate of {p} failed: {rc}')
    _fsync_after_return(ctx, v, p, healed)
  home = {p: ctx.ok(v, 'stat', path=p)['size'] for p in files}

  def contents(i, hole=True):  # cut off, or made longer by a hole
    bad = []
    for p in files:
      kept = min(old, want[p])
      if hole or kept == want[p]:
        bad.append(_wrong_bytes(ctx, i, p, 7, kept, want[p]))
        continue
      # The hole reads as EIO while the owner of its page is down (#1721).
      r = ctx.verdict(i, path=p, size=kept, seed=7, tail=False)
      if not r.get('ok') or r['ret']['mismatch']:
        bad.append(f'node{i} {p}: {r.get("err") or r["ret"]["mismatch"]}')
    return [b for b in bad if b]

  bad = contents(v) if home == want else []
  _take_down(ctx, v)
  time.sleep(45)  # declared dead; its stand-in serves these files
  got = {p: int(_sh_until(ctx, 0, f'stat -c %s {p}', 'stat')) for p in files}
  sizes = [(old, want[p], home[p], got[p]) for p in files]
  ctx.note(f'sizes (before, truncated to, at the home, at its stand-in): '
           f'{sizes}')
  bad += contents(0, hole=False) if got == want else []
  _bring_back(ctx, v)
  back = [int(_sh_until(ctx, v, f'stat -c %s {p}', 'stat')) for p in files]
  ctx.note(f'sizes once the home is back: {back}')
  ctx.check(home == want and got == want,
            f'truncates lost after an fsync (before, truncated to, at the '
            f'home, at its stand-in): {sizes}')
  ctx.check(back == list(want.values()), f'sizes after the return: {back}')
  bad += contents(v)
  ctx.check(not bad, f'contents: {bad}')


@test('names_over_false_death', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_names_over_false_death(ctx):
  """See _names_over_false_death."""
  _names_over_false_death(ctx, again=False)


@test('names_over_second_false_death', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_names_over_second_false_death(ctx):
  """The same, but the home was held dead once before. It has then written
  each directory whole, and writes the same bytes again when it loads it the
  second time: a change made to the dropped copy lands where that copy
  expects it, so nothing notices."""
  _names_over_false_death(ctx, again=True)


def _names_over_false_death(ctx, again):
  """A create, an unlink and a mkdir are under way at the directory's home,
  which has loaded the directory but not changed it yet, while the others hold
  that node dead, though it runs, and it returns. The home then loads the
  directory again, and another node makes and fsyncs a file there. The three
  changes must succeed (#1682), and nothing that succeeded may be missing on
  any node, also once the home is down."""
  n = len(ctx.hosts)
  v = n - 1
  vh = ctx.hosts[v]
  dirs = [os.path.dirname(p) for _, p in _files_homed_on(ctx, v, want=3)][:3]
  ctx.ok(v, 'sh', cmd=f'mv {dirs[1]}/f {dirs[1]}/held_f')
  ops = [(f'echo 1 > {dirs[0]}/held_new', f'{dirs[0]}/held_new', True),
         (f'rm {dirs[1]}/held_f', f'{dirs[1]}/held_f', False),
         (f'mkdir {dirs[2]}/held_sub', f'{dirs[2]}/held_sub', True)]
  there = {}  # path -> whether it must be there
  synced = []  # files that hold '1', fsynced
  time.sleep(3)
  if again:
    _held_dead_and_back(ctx, v)
    time.sleep(10)
    for i in range(n):  # the home loads the directories, and writes them
      _sh_until(ctx, i, 'ls ' + ' '.join(dirs), 'listing')
  done = f'{ctx.cl.local_root}/named'
  ctx.ok(v, 'sh', cmd=f'rm -f {done}.* {done}_err.*')

  def wrong(when, nodes):
    bad = []
    for i in nodes:
      seen = _sh_until(ctx, i, f"bash -c 'ls -d {dirs[0]}/* {dirs[1]}/* "
                               f"{dirs[2]}/* 2> /dev/null; true'", 'listing')
      bad += [(when, f'node{i}', p, 'missing' if want else 'still there')
              for p, want in there.items() if (p in seen.split()) != want]
      for p in synced:
        if p in seen.split():
          text = _sh_until(ctx, i, f'cat {p}', 'reading')
          if text != '1':
            bad.append((when, f'node{i}', p, f'reads {text!r}'))
    return bad

  ctx.cl.hold_creates(vh, 'located')
  try:
    for k, (op, _, _) in enumerate(ops):
      ctx.ok(v, 'sh', cmd=f"setsid nohup bash -c '({op}) 2> {done}_err.{k}; "
                          f"echo $? > {done}.{k}'"
                          f" > /dev/null 2>&1 < /dev/null &")
    time.sleep(3)
    early = ctx.ok(v, 'sh', cmd=f'ls {done}.*')
    ctx.check(early['rc'] != 0, f'a change was not held: {early}')
    _held_dead_and_back(ctx, v)
    time.sleep(10)  # every node knows that v is back
    for i in range(n - 1):  # not on v: the held change locks the directory
      _sh_until(ctx, i, 'ls ' + ' '.join(dirs), 'listing')
    for d in dirs if not again else []:
      _sh_until(ctx, 0, f"bash -c 'echo 1 > {d}/other && sync {d}/other {d}'",
                'create meanwhile')
      there[f'{d}/other'] = True
      synced.append(f'{d}/other')
    bad = wrong('held', range(n - 1))
  finally:
    ctx.cl.hold_creates(vh, None)
  failed = []
  for k, (op, path, want) in enumerate(ops):
    if _sh_until(ctx, v, f'cat {done}.{k}', op) == '0':
      there[path] = want
    else:  # an error promises nothing
      failed.append((op, ctx.ok(v, 'sh', cmd=f'cat {done}_err.{k}')['out']))
  bad += wrong('at once', range(n))
  _take_down(ctx, v)
  time.sleep(45)  # declared dead; its stand-in serves these directories
  bad += wrong('home down', range(n - 1))
  _bring_back(ctx, v)
  bad += wrong('home back', range(n))
  ctx.check(not bad and not failed,
            f'{len(bad)} answers miss a change that succeeded: {bad[:8]}; '
            f'failed: {failed}')


@test('mtime_set_back_by_standin', 'fault', min_nodes=3, redeploy_after=True,
      timeout=900, needs_replication=True)
def t_mtime_set_back_by_standin(ctx):
  """A file's mtime is set into the future at its home. While the home is
  down it is set to an earlier date, and the mode is changed. The home must
  take over both when it returns: the record with the later mtime is not the
  newer one."""
  n = len(ctx.hosts)
  v = n - 1
  p = _files_homed_on(ctx, v, want=1)[0][1]
  late, early = 1900000000, 1600000000
  ctx.ok(v, 'sh', cmd=f'touch -m -d @{late} {p} && sync {p}')
  _down_and_dead(ctx, v)
  _sh_until(ctx, 0, f'touch -m -d @{early} {p}', 'touch at the stand-in')
  _sh_until(ctx, 0, f'chmod 640 {p}', 'chmod at the stand-in')
  _bring_back(ctx, v)
  want = f'{early} 640'
  got = [_sh_until(ctx, i, f'stat -c "%Y %a" {p}', 'stat').strip()
         for i in range(n)]
  ctx.check(got == [want] * n, f'mtime and mode after the return: {got}, '
                               f'want {want} on every node')


@test('size_grown_at_standin_after_utimens', 'fault', min_nodes=3,
      redeploy_after=True, timeout=900, needs_replication=True)
def t_size_grown_at_standin(ctx):
  """A file is written and its times are set. Then its home is held dead,
  though it runs, and only now the new size is sent: to the stand-in, with a
  write time before the last change of the inode. No node was lost, so an fsync
  after the home's return succeeds, and the bytes must be there."""
  n = len(ctx.hosts)
  v = n - 1
  seed, p = _files_homed_on(ctx, v, want=1)[0]
  h = ctx.ok(0, 'open', path=p, flags='rw')
  ctx.ok(0, 'fpwrite', h=h, off=_SZ_STEP, length=_SZ_STEP, seed=seed)
  if ctx.cl.fs_backend == 'hash':
    # Its mount joins small writes for a second. The home must have the size
    # when the times are set: that stores it for the stand-in. A size that is
    # only in the home's memory is not seen in the outage.
    time.sleep(3)
  ctx.ok(1, 'sh', cmd=f'touch -m -d @1600000000 {p}')
  want = 2 * _SZ_STEP
  seen = {'before': ctx.ok(1, 'stat', path=p)['size']}

  def close_in_outage():
    time.sleep(10)  # the other nodes notice by their own probes
    ctx.ok(0, 'close', h=h)
    seen['at the stand-in'] = int(_sh_until(ctx, 1, f'stat -c %s {p}', 'stat'))

  _held_dead_and_back(ctx, v, close_in_outage)
  synced = ctx.ok(0, 'sh', cmd=f'sync {p}')
  got = [int(_sh_until(ctx, i, f'stat -c %s {p}', 'stat')) for i in range(n)]
  ctx.note(f'sizes: {seen}, {got} after the return; fsync: {synced["rc"]} '
           f'{synced["err"][-200:]}')
  ctx.check(seen['at the stand-in'] == want,
            f'the size was not sent in the outage: {seen}')
  ctx.check(synced['rc'] == 0, 'fsync failed, but no node was lost')
  ctx.check(got == [want] * n, f'fsynced bytes missing: {got}, want {want}')
  bad = [b for b in (_wrong_bytes(ctx, i, p, seed, want, want)
                     for i in range(n)) if b]
  ctx.check(not bad, f'contents after the return: {bad}')


@test('second_node_dies_in_outage', 'fault', min_nodes=4,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_second_node_dies_in_outage(ctx):
  """While one node is down and the others work in the directories it homes,
  a second node dies that is neither its stand-in nor next to it. What the
  stand-ins hold may be stale from then on, also within a running operation.
  Every operation must end, and once the second death is known all of them
  must work: each record still has a live copy (#1678)."""
  n = len(ctx.hosts)
  first, second = n - 1, 1  # stand-ins: node 0 and node 2
  dirs = [ctx.p(f'sn_{k}') for k in range(16 * n)]  # homed on every node
  _sh_until(ctx, 0, "bash -c 'for d in " + ' '.join(dirs) +
            "; do mkdir -p $d && echo 1 > $d/old || exit 1; done'", 'setup')
  time.sleep(10)  # copied to the stand-ins
  _take_down(ctx, first)
  time.sleep(45)  # declared dead; its stand-in serves its directories
  users = [i for i in range(n) if i not in (first, second)]
  killed = {}

  def kill_second(_):
    time.sleep(15)
    _take_down(ctx, second)
    killed['at'] = time.time()

  outs = parallel(
      lambda f: f[0](f[1]),
      [(lambda i: ctx.ok(i, 'op_stalls', dirs=dirs, tag=f'n{i}', secs=120,
                         timeout=300), i) for i in users] + [(kill_second, 0)])
  for o in outs:
    if isinstance(o, Exception):
      raise o
  known = killed['at'] + 45  # the second death is declared well before this
  late_bad = []
  for kind in outs[0]:
    slow = [x for o in outs[:-1] for x in o[kind]['slow']]
    bad = [x for x in slow if x[2]]
    late = [x for x in slow if x[0] > known and (x[2] or x[1] > 5000)]
    late_bad += [[kind] + x for x in late]
    ctx.note(f'{kind}: {sum(o[kind]["n"] for o in outs[:-1])} in all, longest '
             f'{max((x[1] for x in slow), default=0.0):.0f} ms, failed: '
             f'{len(bad)}, of them after the second death was known: '
             f'{sum(1 for x in late if x[2])}')
    for x in bad[:10]:
      ctx.note(f'{kind} failed: {x[2]} after {x[1]:.0f} ms, started '
               f'{x[0] - killed["at"]:.1f} s after the kill, {x[4]}')
  ctx.check(not late_bad, f'{len(late_bad)} operations failed or took over 5 s '
                          f'after the second death was known: {late_bad[:5]}')
  _bring_back(ctx, second)
  _bring_back(ctx, first)


@test('link_home_cannot_ask_peers', 'fault', min_nodes=2,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_link_home_cannot_ask_peers(ctx):
  """A stand-in gives a file a second name. The home returns, but the nodes
  that are up do not answer when it asks for a newer record: it must fail
  the removal of the first name, not carry it out on its own older count,
  which would empty the file. Once they answer, everything works."""
  n = len(ctx.hosts)
  size = 256 * 1024
  a, b = ctx.p('ask_a'), ctx.p('ask_b')
  ctx.ok(0, 'write_file', path=a, size=size, seed=13, fsync=True)
  home = inode_home(ctx, 0, a)
  ctx.check(home is not None and home < n, f'no home for {a}: {home}')
  s = (home + 1) % n
  ctx.note(f'home node{home}, stand-in node{s}')
  _take_down(ctx, home)
  _sh_until(ctx, s, f'ln {a} {b}', 'link at the stand-in')
  ctx.cl.silence_peers(ctx.hosts[home], True)
  _bring_back(ctx, home)
  t0 = time.time()
  r = ctx.ok(home, 'sh', cmd=f'timeout 100 stat -c %h {a}', timeout=120)
  ctx.metrics['stat_unanswered_s'] = round(time.time() - t0, 1)
  ctx.check(r['rc'] not in (0, 124), f'stat with no peer answering: {r}, '
                                     f'want an I/O error in bounded time')
  ctx.cl.silence_peers(ctx.hosts[home], False)
  _check_link(ctx, home, b, size, 13, 2, 'once the peers answer')
  _sh_until(ctx, home, f'rm {a}', 'removing the first name')
  time.sleep(5)  # the purge of a file taken for nameless
  for i in range(n):
    _check_link(ctx, i, b, size, 13, 1, 'after the first name was removed')


def _file_two_down(ctx, dirs, size):
  """Take down a file's home and then the node standing in for it, such that
  the next node can still serve the file.
  Return (path, home), or None if no pair of nodes allows it."""
  n = len(ctx.hosts)
  homes = {}
  for d in dirs:
    ctx.ok(0, 'mkdir', path=d)
    for k in range(3 * n):
      p = f'{d}/a{k}'
      ctx.ok(0, 'write_file', path=p, size=size, seed=12, fsync=True)
      homes.setdefault((d, inode_home(ctx, 0, p)), p)
  for home in range(n):
    s1, s2 = (home + 1) % n, (home + 2) % n
    mine = [homes[(d, home)] for d in dirs if (d, home) in homes]
    _take_down(ctx, home)
    # Stored by the first stand-in, so the second one has a copy to serve.
    kept = []
    for p in mine:
      r = ctx.call(s1, 'sh', cmd=f'timeout 60 chmod 640 {p}')
      if not (r.get('ok') and r['ret']['rc'] == 0):
        time.sleep(20)  # the failover
        r = ctx.call(s1, 'sh', cmd=f'timeout 60 chmod 640 {p}')
      if r.get('ok') and r['ret']['rc'] == 0:
        kept.append(p)
    _take_down(ctx, s1)
    time.sleep(30)  # the second failover
    for p in kept:
      r = ctx.call(s2, 'sh', cmd=f'timeout 60 stat {p}')
      if r.get('ok') and r['ret']['rc'] == 0:
        return p, home
    ctx.note(f'nodes {home},{s1} down: none of {len(kept)} files reachable')
    _bring_back(ctx, s1)
    _bring_back(ctx, home)
  return None


@test('link_made_by_second_standin', 'fault', min_nodes=4,
      redeploy_after=True, timeout=2400, needs_replication=True)
def t_link_made_by_second_standin(ctx):
  """A file's home goes down, then the node standing in for it. The second
  stand-in gives the file another name. When both are back, the first live
  node after the home is not the one with the latest record: the home must
  find it all the same, or removing one name empties the file."""
  if REMOTE_COPIES < 2:
    raise TestUnsupported('two nodes are down: CLIO_SUITE_REMOTE_COPIES=2')
  n = len(ctx.hosts)
  size = 8 * MiB
  top = os.path.dirname(ctx.dir)
  dirs = [f'{top}/far_{os.getpid()}_{k}' for k in range(8)]
  got = _file_two_down(ctx, dirs, size)
  if got is None:
    raise TestUnsupported('every pair of nodes holds metadata of the path')
  a, home = got
  b = os.path.dirname(a) + '/linked'
  s1, s2 = (home + 1) % n, (home + 2) % n
  ctx.note(f'{a}: home node{home}, stand-ins node{s1} then node{s2}')
  _sh_until(ctx, s2, f'ln {a} {b}', 'link at the second stand-in')
  _bring_back(ctx, s1)
  _bring_back(ctx, home)
  time.sleep(5)
  _sh_until(ctx, home, f'stat {b}', 'the second name at the returned home')
  _sh_until(ctx, home, f'rm {a}', 'removing the first name')
  time.sleep(5)  # the purge of a file taken for nameless
  for i in range(n):
    _check_link(ctx, i, b, size, 12, 1, 'after the first name was removed')
  ctx.ok(0, 'sh', cmd=f'rm -rf {top}/far_{os.getpid()}_*', timeout=120)


@test('truncate_while_writer_node_down', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1800)
def t_truncate_while_writer_node_down(ctx):
  """Issue #1662: a truncate first has every node with a write handle open
  on the file land the page writes it buffered. A writer node killed with
  its handle open (and writes buffered) must not hang the truncate: it
  completes within a bound, and every survivor then sees the truncated
  size, also after the dead node is back."""
  n = len(ctx.hosts)
  MiB = 1 << 20
  p = ctx.p('wdown')
  ctx.ok(0, 'write_file', path=p, size=8 * MiB, seed=5, fsync=True)
  home = inode_home(ctx, 0, p)
  # The writer is not the inode's home (that is truncate_during_failover)
  # and not the truncating node.
  w = next(i for i in range(1, n) if i != home)
  a = next(i for i in range(n) if i not in (w, home))
  ctx.note(f'home node{home}; writer node{w}; truncating from node{a}')
  h = ctx.ok(w, 'open', path=p, flags='w')
  ctx.ok(w, 'fpwrite', h=h, off=0, length=4 * MiB, seed=6, timeout=300)
  wh = ctx.hosts[w]
  ctx.cl.kill_fuse(wh)
  ctx.cl.kill_runtime(wh)
  ctx.cl.agents.pop(wh, None)
  t0 = time.time()
  r = ctx.call(a, 'truncate', path=p, size=MiB + 777, timeout=240)
  dt = time.time() - t0
  ctx.metrics['truncate_s'] = round(dt, 1)
  ctx.check(r['ok'], f'truncate with the writer node down failed: {r}')
  ctx.check(dt < 90, f'truncate with the writer node down took {dt:.0f} s')
  for i in range(n):
    if i == w:
      continue
    sz = ctx.ok(i, 'stat', path=p)['size']
    ctx.check(sz == MiB + 777, f'node{i} sees size {sz}, want {MiB + 777}')
  ctx.cl.start_runtime(wh)
  ctx.check(ctx.cl.runtime_up(wh), f'{wh} runtime did not restart')
  time.sleep(3)
  ctx.check(ctx.cl.mount(wh), f'{wh} remount failed')
  time.sleep(5)
  for i in range(n):
    sz = ctx.ok(i, 'stat', path=p)['size']
    ctx.check(sz == MiB + 777, f'node{i} sees size {sz} after node{w} '
                               f'returned, want {MiB + 777}')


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


def wrong_file(ctx, i, path, size, seed):
  """Read a file on node i and compare it with what was written.
  @return what is wrong with it, None when it is right"""
  r = ctx.call(i, 'verify_file', path=path, size=size, seed=seed,
               timeout=OP_DEADLINE)
  return None if r.get('ok') else f'node{i} {path}: {r.get("err")}'


def check_file(ctx, i, path, size, seed):
  """Fail the test unless node i reads what was written to the file."""
  wrong = wrong_file(ctx, i, path, size, seed)
  ctx.check(wrong is None, wrong)


def _reads_while_unchecked(ctx, home, dirs):
  """Node `home` does not know the volume's version yet: what exists is
  served, and what it does not have is "Host is down", not "no such file".
  @return how many directories said so"""
  down = 0
  for d in dirs:
    check_file(ctx, home, f'{d}/f', 64, 1)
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
  h = ctx.hosts[new]
  try:
    cl.kill_fuse(h)
    cl.kill_runtime(h)
    cl.start_runtime(h)
    ctx.check(cl.runtime_up(h) is True, f'node{new} {h}: runtime did not start')
    # Not required to succeed: the others may stop serving before it is done,
    # and it reads the root directory from one of them.
    ctx.metrics['newer_node_mounted'] = cl.mount(h) is True
    cl.agents.pop(h, None)
  finally:
    cl.extra_env.pop('CLIO_TEST_VOLUME_VERSION')
  t0 = time.time()
  for i in (i for i in range(n) if i != new):
    for op, kw in (('stat', {}), ('verify_file', dict(size=4096, seed=1)),
                   ('listdir', {}),
                   ('write_file', dict(size=64, seed=2, flags='wcx'))):
      p = {'listdir': ctx.dir, 'write_file': ctx.p(f'new{i}')}.get(
          op, ctx.p('f'))
      while ctx.verdict(i, op, path=p, timeout=OP_DEADLINE, **kw).get('ok'):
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


def _reads_of_open_files(ctx, via, handles):
  """Read the files {k: handle} that node `via` opened before the outage (the
  k-th has 64 bytes of seed k): they need no name, which may be lost as well.
  @return {k: (what is wrong, '' if nothing; seconds)}"""
  out = {}
  for k, h in handles.items():
    t0 = time.time()
    r = ctx.call(via, 'fpread_verify', h=h, off=0, length=64, seed=k,
                 timeout=OP_DEADLINE)
    says = str(r.get('err')) if not r.get('ok') else \
        f'wrong data: {r["ret"]}' if r['ret'] else ''
    out[k] = (says[:90], time.time() - t0)
  return out


def _kill_node(ctx, i):
  """Kill node i's mount and runtime."""
  ctx.cl.kill_fuse(ctx.hosts[i])
  ctx.cl.kill_runtime(ctx.hosts[i])


def _file_with_home(ctx, home):
  """Create an empty file whose inode is homed on node `home`.
  @return its path"""
  ctx.ok(home, 'makedirs', path=ctx.dir)
  for k in range(64):
    p = ctx.p(f'd{k}', 'log')  # the home can depend on the directory
    ctx.ok(home, 'makedirs', path=os.path.dirname(p))
    ctx.ok(home, 'write_file', path=p, size=0, seed=0)
    got = inode_home(ctx, home, p)
    if got == home:
      return p
  ctx.check(False, f'no file has node{home} as its home, the last has {got}')


def _start_one_first(ctx, first):
  """Every node is down: start `first` alone, the others a minute later."""
  n = len(ctx.hosts)
  ctx.cl.start_runtime(ctx.hosts[first])
  time.sleep(60)
  for i in (i for i in range(n) if i != first):
    ctx.cl.start_runtime(ctx.hosts[i])
  for h in ctx.hosts:
    ctx.check(ctx.cl.runtime_up(h) is True, f'{h}: runtime did not start')
    ctx.check(ctx.cl.mount(h, timeout=300) is True, f'{h}: no mount')
    ctx.cl.agents.pop(h, None)


def _must_survive(ctx, ret):
  """What an append_records result promises to survive a crash: on the
  `filesystem` backend all that write() accepted (it is stored before write()
  returns), on the others what an fsync covered.
  @return (set of sequence numbers, set of those that may be there too)"""
  acked = runs_to_set(ret['acked'])
  want = acked if ctx.cl.fs_backend == 'filesystem' else _fsync_covered(
      acked, ret.get('synced', []), ret.get('fsync_fails', []))
  return want, acked - want


def _check_appends(ctx, path, want, maybe):
  """Wait until the file has all of it, then check it from every node. An
  append no fsync covered may be left as zeros by a crash: its place was
  reserved, its bytes died with a node. Never more of them than such appends
  (`maybe`, and one in flight per writer)."""
  size, end = 64 * sum(len(w) for w in want.values()), time.time() + 60
  while time.time() < end and ctx.ok(0, 'stat', path=path)['size'] < size:
    time.sleep(2)
  time.sleep(5)
  for i in range(len(ctx.hosts)):
    check_records(ctx, i, path, want, maybe, zeros_ok=True)
    zero = ctx.metrics.get(f'node{i}_zero_records', 0)
    unsynced = sum(len(m) for m in maybe.values()) + len(want)
    ctx.check(zero <= unsynced, f'node{i}: {zero} records of zeros, but only '
                                f'{unsynced} appends were not fsynced')


@test('appends_of_restarted_writer', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_appends_of_restarted_writer(ctx):
  """A node appends to a file whose home is down. Then the others go down too
  and the writer starts alone. On the `filesystem` backend its appends wait in
  the CTE for the home, many of them on nodes that cannot be asked at its
  start. They still have to get into the file, in order and once each, when
  the nodes are back (#1800)."""
  n, home, writer = len(ctx.hosts), 0, 1
  ctx.cl.extra_env['CLIO_NET_DEAD_FAIL_FAST'] = '1'
  p = _file_with_home(ctx, home)
  _kill_node(ctx, home)
  time.sleep(40)
  # The last record is fsynced and then the file is closed.
  ret = ctx.ok(writer, 'append_records', timeout=400, path=p, writer=writer,
               count=3000, fsync_every=600)
  if ctx.cl.fs_backend == 'filesystem':
    ctx.check(not ret['synced'] and ret['close_err'],
              f'fsync or close succeeded with the appends not in the file: '
              f'{ret["synced"][:3]}, close {ret["close_err"]}')
  want, maybe = _must_survive(ctx, ret)
  ctx.metrics['wanted'] = len(want)
  ctx.check(want, f'nothing was appended: {ret["fails"][:3]}')
  for i in (i for i in range(n) if i != home):
    _kill_node(ctx, i)
  _start_one_first(ctx, writer)
  _check_appends(ctx, p, {writer: want}, {writer: maybe})


@test('appends_home_starts_alone', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_appends_home_starts_alone(ctx):
  """Every runtime is killed while two nodes append to one file, and the
  file's home starts alone. It cannot read the appends it was merging when it
  died. They must not be taken for merged: that left holes (#1800)."""
  n, home, writers = len(ctx.hosts), 0, (1, 2)
  p = _file_with_home(ctx, home)
  got = {}

  def app(w):
    got[w] = ctx.a(w).call('append_records', timeout=300, path=p, writer=w,
                           count=10 ** 7, max_secs=25, fsync_every=50,
                           close=False)
  ts = [threading.Thread(target=app, args=(w,)) for w in writers]
  for t in ts:
    t.start()
  time.sleep(15)
  parallel(ctx.cl.kill_runtime, ctx.hosts)
  for t in ts:
    t.join()
  want, maybe = {}, {}
  for w in writers:
    ctx.check(got[w].get('ok'), f'writer {w}: {got[w].get("err")}')
    want[w], maybe[w] = _must_survive(ctx, got[w]['ret'])
    # A write that failed may have been stored all the same.
    maybe[w] |= {k for k, *_ in got[w]['ret']['fails']}
  ctx.metrics['wanted'] = sum(len(w) for w in want.values())
  for i in range(n):
    ctx.cl.kill_fuse(ctx.hosts[i])
  _start_one_first(ctx, home)
  _check_appends(ctx, p, want, maybe)


@test('emptied_while_node_down', 'fault', min_nodes=3, redeploy_after=True,
      timeout=2400, needs_replication=True)
def t_emptied_while_node_down(ctx):
  """A node comes back with an empty store while another one is down. For
  every file that existed it may say what is wrong, but not that there is no
  such file: a program would then create it again (#1602, #1606). Once the
  failover had its time, it says so at once: where the only copy is lost too,
  each access used to wait 15 s and then report an I/O error (#1761). The same
  for the data of a file that is still open."""
  cl, n, home = ctx.cl, len(ctx.hosts), 1
  gone, late, unread, zeros, stay = {}, [], 0, 0, 0
  for down in (i for i in range(n) if i != home):
    files = []
    for k in range(24):
      d = f'{ctx.dir}/e{down}_{k}'
      ctx.ok(k % n, 'makedirs', path=d)
      ctx.ok(k % n, 'write_file', path=f'{d}/f', size=64, seed=k, fsync=True)
      files.append(f'{d}/f')
    via = next(i for i in range(n) if i not in (home, down))
    handles = {k: ctx.ok(via, 'open', path=p) for k, p in enumerate(files)
               if k % n != via}  # not those it wrote: it has their data
    owner = {k: page_owner(ctx.ok(via, 'fstat', h=h)['ino'], 0, n)
             for k, h in handles.items()}
    for i in (home, down):
      cl.kill_fuse(ctx.hosts[i])
      cl.kill_runtime(ctx.hosts[i])
    cl.wipe(ctx.hosts[home])
    cl.start_runtime(ctx.hosts[home])
    ctx.check(cl.runtime_up(ctx.hosts[home]) is True, 'runtime did not start')
    for when in ('at once', '30 s later'):
      said, slowest = [], 0.0
      for p in files:
        t0 = time.time()
        r = ctx.call(via, 'stat', path=p, timeout=OP_DEADLINE)
        took = time.time() - t0
        slowest = max(slowest, took)
        if not r.get('ok'):
          said.append(str(r.get('err')))
          if when != 'at once' and (took > 5 or 'EHOSTDOWN' not in said[-1]):
            late.append(f'node{down} down: {said[-1][:60]} in {took:.1f} s')
      ctx.note(f'node{down} down, {when}: {len(said)} of {len(files)} not '
               f'readable, {sorted(set(said))}, slowest {slowest:.1f} s')
      gone[f'node{down} down, {when}'] = sum('ENOENT' in e for e in said)
      if when != 'at once':
        got = _reads_of_open_files(ctx, via, handles)
        for k, (says, took) in got.items():
          if owner[k] == home and 'wrong data' in says:
            zeros += 1  # its owner is up, but empty: #1765
          elif says:
            unread += 1
            if took > 5 or 'EHOSTDOWN' not in says:
              late.append(f'read of file {k}: {says} in {took:.1f} s')
        ctx.note(f'node{down} down, open files whose data cannot be read: '
                 f'{sorted((owner[k], v[0]) for k, v in got.items() if v[0])}')
      time.sleep(30 if when == 'at once' else 0)
    cl.start_runtime(ctx.hosts[down])
    ctx.check(cl.runtime_up(ctx.hosts[down]) is True, 'runtime did not start')
    time.sleep(5)
    ctx.check(all(m is True for m in parallel(
        cl.mount, [ctx.hosts[home], ctx.hosts[down]])), 'mount failed')
    for i in (home, down):
      cl.agents.pop(ctx.hosts[i], None)
    for k, (says, _) in _reads_of_open_files(ctx, via, handles).items():
      if owner[k] == home and 'wrong data' in says:
        stay += 1  # zeros from a cache (#1765)
      else:
        ctx.check(not says, f'file {k} after both are back: {says}')
    for h in handles.values():
      ctx.call(via, 'close', h=h, timeout=OP_DEADLINE)
  ctx.metrics.update(no_such_file=str(gone), data_not_readable=unread,
                     read_as_zeros=zeros, still_zeros_after=stay)
  ctx.check(unread > 0, 'every open file could be read: that part checked '
                        'nothing')
  ctx.check(not any(gone.values()),
            f'existing files called missing: {gone}')
  ctx.check(not late, f'{len(late)} accesses did not say at once that the host '
                      f'is down: {late[:4]}')


@test('neighbour_of_emptied_node_creates', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_neighbour_of_emptied_node(ctx):
  """A node lost its store once. The next one, which has the copies of its
  records, did not: after a restart, and with a third node down, it must still
  create files in directories that have none yet (#1602)."""
  cl, n, lost = ctx.cl, len(ctx.hosts), 1
  neighbour, down = lost + 1, (lost + 2) % n
  # A node that has never made a file is new to the others when it comes back
  # empty: they have no record of its ids.
  for k in range(8 * n):
    ctx.ok(k % n, 'write_file', path=f'{ctx.dir}/b{k}', size=64, seed=k,
           fsync=True)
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
        check_file(ctx, i, p, 64, k)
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
      wrong = wrong_file(ctx, i, p, 64, seed)
      if wrong is not None:
        lost.append(wrong)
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
      check_file(ctx, i, f'{d}/again', 64, 1)


def _made_two_down(ctx, home, want=24):
  """Make directories with one file each while `home` and the node after it
  are down, through the node after those: it stores what they home.
  @return the directories made (none if the paths cannot be reached)"""
  n, by = len(ctx.hosts), (home + 2) % len(ctx.hosts)
  _take_down(ctx, home)
  _take_down(ctx, (home + 1) % n)
  time.sleep(40)  # both failovers
  made = []
  for k in range(3 * want):
    d = f'{ctx.cl.mnt}/{ctx.name}_{home}_{k}'
    if (ctx.call(by, 'mkdir', path=d, timeout=OP_DEADLINE).get('ok') and
        ctx.call(by, 'write_file', path=f'{d}/first', size=64, seed=1,
                 fsync=True, timeout=OP_DEADLINE).get('ok')):
      made.append(d)
    if len(made) >= want or (k >= 7 and not made):
      break
  _bring_back(ctx, (home + 1) % n)
  _bring_back(ctx, home)
  time.sleep(20)  # the hand-backs
  return made


def _old_or_error(ctx, via, dirs, mode):
  """Look at directories that hold "first" and "second".
  @return (those shown as they were before "second" or the mode change, how
  many gave an error)"""
  old, errs = [], 0
  for d in dirs:
    ls = ctx.call(via, 'listdir', path=d, timeout=OP_DEADLINE)
    st = ctx.call(via, 'sh', cmd=f'timeout 50 stat -c %a {d}',
                  timeout=OP_DEADLINE)
    errs += not (ls.get('ok') and st.get('ok') and st['ret']['rc'] == 0)
    if ls.get('ok') and not {'first', 'second'} <= set(ls['ret']):
      old.append(f'{d} lists {ls["ret"]}')
    if (st.get('ok') and st['ret']['rc'] == 0 and
        st['ret']['out'].strip() != mode):
      old.append(f'{d} has mode {st["ret"]["out"].strip()}')
  return old, errs


@test('old_standin_copy_is_not_current', 'fault', min_nodes=4,
      redeploy_after=True, timeout=2400, needs_replication=True)
def t_old_standin_copy(ctx):
  """A node still has copies of directories from an outage in which it stood
  in for their home. The directories change afterwards. Then the home comes
  back with an empty store while the node with its current copies is down: the
  old copies must not be shown, nor be what a new file is added to (#1678)."""
  cl, n = ctx.cl, len(ctx.hosts)
  home, dirs = 0, []
  while home < n and not dirs:
    dirs = _made_two_down(ctx, home)
    home += not dirs
  if not dirs:
    raise TestUnsupported('every pair of nodes holds metadata of the path')
  holder, via = (home + 1) % n, (home + 2) % n
  for k, d in enumerate(dirs):
    ctx.ok(k % n, 'write_file', path=f'{d}/second', size=64, seed=2,
           fsync=True)
    _sh_until(ctx, k % n, f'chmod 711 {d}', 'chmod')
  for i in range(n):
    old, errs = _old_or_error(ctx, i, dirs, '711')
    ctx.check(not old and not errs, f'before the second outage, node{i}: '
                                    f'{old[:3]}, {errs} errors')
  _take_down(ctx, home)
  _take_down(ctx, holder)
  cl.wipe(ctx.hosts[home])
  cl.start_runtime(ctx.hosts[home])
  ctx.check(cl.runtime_up(ctx.hosts[home]) is True, 'runtime did not start')
  time.sleep(20)  # until the holder counts as down
  old, errs = _old_or_error(ctx, via, dirs, '711')
  ctx.metrics['errors_meanwhile'] = f'{errs} of {len(dirs)}'
  third = [d for d in dirs if ctx.call(
      via, 'write_file', path=f'{d}/third', size=64, seed=3, fsync=True,
      timeout=OP_DEADLINE).get('ok')]
  ctx.metrics['made_meanwhile'] = f'{len(third)} of {len(dirs)}'
  cl.start_runtime(ctx.hosts[holder])
  ctx.check(cl.runtime_up(ctx.hosts[holder]) is True, 'runtime did not start')
  time.sleep(10)
  back = [ctx.hosts[home], ctx.hosts[holder]]
  ctx.check(all(m is True for m in parallel(cl.mount, back)), 'mount failed')
  for h in back:
    cl.agents.pop(h, None)
  lost = []
  for i in range(n):
    for d in dirs:
      for seed, f in enumerate(('first', 'second', 'third'), 1):
        if f == 'third' and d not in third:
          continue
        r = ctx.call(i, 'verify_file', path=f'{d}/{f}', size=64, seed=seed,
                     timeout=OP_DEADLINE)
        if not r.get('ok') or r['ret']['mismatch']:
          lost.append(f'node{i} {d}/{f}: {r.get("err") or "wrong bytes"}')
    later, bad = _old_or_error(ctx, i, dirs, '711')
    lost += [f'node{i} {x}' for x in later]
    lost += [f'node{i}: {bad} errors'] if bad else []
  ctx.check(not old, f'{len(old)} old copies were shown: {old[:3]}')
  ctx.check(not lost, f'{len(lost)} wrong after all nodes were back: '
                      f'{lost[:3]}')
  for d in dirs:
    ctx.ok(via, 'rmtree', path=d)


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
    check_file(ctx, i, p, 64, 1)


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
        check_file(ctx, i, p, w[0], w[1])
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
  ctx.check(ctx.cl.runtime_up(h), f'{h} runtime did not restart')
  time.sleep(3)
  ctx.check(ctx.cl.mount(h), f'{h} remount failed')
  ctx.cl.agents.pop(h, None)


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


def _copy_away(err):
  """Whether an error says that no copy can be reached: EIO, or EHOSTDOWN
  when the CTE knows that a node that is down may have one (#1761)."""
  return 'EIO' in str(err) or 'EHOSTDOWN' in str(err)


def _check_hole_owner_down(ctx, owner, files, hole, size):
  """Kill node `owner`, read the holes of `files` on the others, bring it
  back and read them on every node. While it is down its stand-in cannot tell
  a hole from a page it was never sent, so an error is a right answer then:
  EIO, or EHOSTDOWN (#1761); other bytes than zeros never are."""
  n = len(ctx.hosts)
  ctx.cl.kill_runtime(ctx.hosts[owner])
  wrong, refused = _cut_bytes_seen(ctx, [i for i in range(n) if i != owner],
                                   files, hole, size)
  ctx.metrics['files_refused_owner_down'] = len(refused)
  if refused:
    ctx.note(f'owner down, refused: {list(refused.items())[:2]}')
  ctx.check(not wrong, f'owner down, not a hole any more: {wrong}')
  odd = {k: v for k, v in refused.items()
         if not all(_copy_away(w) for w in v.values())}
  ctx.check(not odd, f'owner down, refused with another error: {odd}')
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
  """Create synced files of one step, one per directory. Returns
  [(seed, path)] of those homed on `home` together with their directory (a
  file is homed where its directory is, unless
  CLIO_HASH_FS_LOCAL_INODE_HOME=1 homes it where it was made)."""
  files = []
  for k in range(dirs):
    ctx.ok(home, 'sh', cmd=f"mkdir {ctx.p(f'sz_{k}')}")
    p = ctx.p(f'sz_{k}/f')
    ctx.ok(home, 'write_file', path=p, size=_SZ_STEP, seed=k, fsync=True)
    d = ctx.ok(home, 'stat', path=os.path.dirname(p))['ino']
    if (inode_home(ctx, home, p) == home and
        blob_hash(*tag_of_ino(d), 'd.0') % len(ctx.hosts) == home):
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
      r = ctx.verdict(i, path=p, size=steps * _SZ_STEP, seed=k)
      ctx.check(r.get('ok'), f'{when}: node{i} reading {p}: {r.get("err")}')
      if not r['ret']['ok']:
        wrong.setdefault((when, kind), set()).add((k, r['ret']['size']))


def _check_sizes_or_eio(ctx, when, files, nodes, wrong, home, inos):
  """Like _check_sizes while both nodes that hold a file's older parts are
  down: EIO or EHOSTDOWN is then the honest answer and is counted; a wrong
  size, wrong bytes or any other error is not. A path needs its directory,
  which is homed on `home` like the file (_files_homed_on) and unchanged since, so its
  two copies are down; a read that fails needs a page whose owner is `home`
  (inos: path -> inode), or a live node had a copy and EIO is wrong too."""
  eio = {'stat': 0, 'verify_file': 0}
  for i in nodes:
    for kind, k, p in files:
      for op, kw in (('stat', {}),
                     ('verify_file', dict(size=_SZ_STEPS * _SZ_STEP, seed=k))):
        r = ctx.verdict(i, op, path=p, **kw)
        if not r.get('ok'):
          ctx.check(_copy_away(r.get('err')), f'{when}: {op}({p}) on node '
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


@test('failed_flush_fsync_elsewhere', 'fault', min_nodes=2,
      redeploy_after=True, timeout=1200)
def t_failed_flush_fsync_elsewhere(ctx):
  """#1732: a buffered write fails when node 0 flushes it, and the other nodes
  fsync the file first. That must not use up the report: every node says EIO,
  node 0 too. Emptied on node 0 and written again, the file is clean there."""
  import errno
  ctx.require_cap('per_handle_peer_loss')
  size, path = 8 * MiB, f'{ctx.dir}/f'
  ctx.ok(0, 'write_file', path=path, size=size, seed=40, fsync=True)
  h = ctx.ok(0, 'open', path=path, flags='rw')
  others = {i: ctx.ok(i, 'open', path=path, flags='rw')
            for i in range(1, len(ctx.hosts))}
  ctx.cl.fail_flushes(ctx.hosts[0], True)
  try:
    ctx.ok(0, 'fpwrite', h=h, off=0, length=size, seed=41, timeout=600)
    ctx.ok(0, 'push_dirty', h=h, timeout=600)
    time.sleep(3)  # flushed, retried and given up
  finally:
    ctx.cl.fail_flushes(ctx.hosts[0], False)

  def fsync(i, hd):
    r = ctx.call(i, 'fsync', h=hd, timeout=600)
    return 'ok' if r.get('ok') else errno.errorcode.get(r.get('errno'))
  got = {f'node{i}': fsync(i, hd) for i, hd in others.items()}
  got['node0'] = fsync(0, h)
  ctx.metrics['fsyncs'] = got
  ctx.check(set(got.values()) == {'EIO'}, f'a write of node 0 failed for good; '
            f'fsyncs, node 0 last: {got}; expected EIO everywhere')
  for i, hd in others.items():
    ctx.call(i, 'close', h=hd)  # may report the loss again
  ctx.ok(0, 'ftruncate', h=h, size=0)
  ctx.ok(0, 'fpwrite', h=h, off=0, length=size, seed=42, timeout=600)
  ctx.ok(0, 'fsync', h=h, timeout=600)
  ctx.ok(0, 'close', h=h)
  v = ctx.ok(0, 'verify_file', path=path, size=size, seed=42, timeout=600)
  ctx.check(v['ok'], f'file emptied, rewritten and fsynced: {v}')


@test('failed_save_is_retried', 'fault', min_nodes=2, redeploy_after=True,
      timeout=1200)
def t_failed_save_is_retried(ctx):
  """No node can save what its write-back cache holds. An fsync must say so,
  on the node that wrote and on another one, and both still read the new
  bytes. Once saving works again the cache does it by itself: the bytes are
  there after all nodes were killed."""
  cl, size, path = ctx.cl, 8 * MiB, f'{ctx.dir}/f'
  ctx.ok(0, 'write_file', path=path, size=size, seed=50, fsync=True)
  h = ctx.ok(0, 'open', path=path, flags='rw')
  for host in ctx.hosts:
    cl.fail_saves(host, True)
  try:
    ctx.ok(0, 'fpwrite', h=h, off=0, length=size, seed=51, timeout=600)
    got = {'writer': ctx.call(0, 'fsync', h=h, timeout=600)}
    h1 = ctx.ok(1, 'open', path=path, flags='rw')
    got['other node'] = ctx.call(1, 'fsync', h=h1, timeout=600)
    ctx.metrics['fsyncs'] = {k: str(r.get('err', 'ok'))[:80]
                             for k, r in got.items()}
    wrong = [k for k, r in got.items() if r.get('ok')]
    ctx.check(not wrong, f'fsync reported success with nothing saved: {wrong}')
    for i in (0, 1):
      v = ctx.ok(i, 'verify_file', path=path, size=size, seed=51, timeout=600)
      ctx.check(v['ok'], f'node {i}, nothing saved yet: {v}')
  finally:
    for host in ctx.hosts:
      cl.fail_saves(host, False)
  for i, hd in ((0, h), (1, h1)):
    ctx.call(i, 'close', h=hd)  # may report the failure again
  time.sleep(30)  # the periodic flush comes every 10 s
  for host in ctx.hosts:
    cl.kill_fuse(host)
    cl.kill_runtime(host)
  parallel(cl.start_runtime, ctx.hosts)
  ctx.check(all(r is True for r in parallel(cl.runtime_up, ctx.hosts)),
            'a runtime did not restart')
  time.sleep(5)
  ctx.check(all(r is True for r in parallel(cl.mount, ctx.hosts)),
            'a remount failed')
  cl.agents.clear()
  for i in (0, 1):
    v = ctx.ok(i, 'verify_file', path=path, size=size, seed=51, timeout=600)
    ctx.check(v['ok'], f'node {i}, all nodes restarted: {v}')


@test('synced_size_standin_dies', 'fault', min_nodes=4, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_synced_size_standin_dies(ctx):
  """Files grow, and are fsynced, while their home is down; then the stand-in
  that acknowledged the sizes is killed too, before the home returns. With
  one remote copy, what the files held before the outage is then on no live
  node: EIO is allowed, an old size is not. Once the home is back, with the
  stand-in still down, the home knows that it lacks changes and may refuse
  what it has (#1801), but not show an old size. When the stand-in is back
  too, all is right (#1566, #1695) (#1690)."""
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
  refused = 0
  for i in live + [victim]:
    for kind, k, p in files:
      r = ctx.verdict(i, 'stat', path=p)
      if not r.get('ok'):
        ctx.check(_copy_away(r.get('err')),
                  f'{when}: stat({p}) on node {i}: {r.get("err")}')
        refused += 1
      elif r['ret']['size'] != _SZ_STEPS * _SZ_STEP:
        wrong.setdefault((when, kind), set()).add((k, r['ret']['size']))
  ctx.note(f'{when}: {refused} of {len(files) * (len(live) + 1)} refused')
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


@test('stale_copy_stands_in', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1500, needs_replication=True)
def t_stale_copy_stands_in(ctx):
  """The node with the copies of some files is down while the files are
  overwritten and grown, with fsync. Then their home dies too, and the node
  with the copies comes back alone. It may refuse, but not show the state it
  has, nor build on it: once the home is back every node reads all synced
  changes, also of files that got another mode meanwhile (#1691)."""
  n = len(ctx.hosts)
  home, copy = n - 2, n - 1
  live = [i for i in range(n) if i not in (home, copy)]
  homed = _files_homed_on(ctx, home, want=9)
  files = [(('grown', 'grown+chmod', 'rewritten')[x % 3], k, p)
           for x, (k, p) in enumerate(homed)]
  _down_and_dead(ctx, copy)
  final = {}
  for kind, k, p in files:
    if kind == 'rewritten':
      final[p] = (_SZ_STEP, k + 1000)
      ctx.ok(live[0], 'write_file', path=p, size=_SZ_STEP, seed=k + 1000,
             fsync=True)
    else:
      final[p] = (_SZ_STEPS * _SZ_STEP, k)
      ctx.ok(live[0], 'close', h=_grow_synced(ctx, live[0], p, k))
  _down_and_dead(ctx, home)
  # Its copies of the root directory may be old too: then it has no mount.
  up = _refuse_start(ctx, copy)
  ctx.metrics['mounted_while_home_down'] = int(up)

  def look(nodes):
    """@return (old, failed) as lists of 'node kind path'"""
    old, failed = [], []
    for i in nodes:
      for kind, k, p in files:
        size, seed = final[p]
        r = ctx.verdict(i, path=p, size=size, seed=seed)
        what = f'node{i} {kind} {os.path.basename(os.path.dirname(p))}'
        if not r.get('ok'):
          failed.append(f'{what}: {r.get("err")}')
        elif not r['ret']['ok']:
          old.append(f'{what} ({r["ret"]["size"]} bytes)')
    return old, failed

  old, failed = look(live + ([copy] if up else []))
  ctx.metrics['old_while_home_down'] = len(old)
  ctx.metrics['refused_while_home_down'] = len(failed)
  done = sum(bool(ctx.call(live[0], 'chmod', path=p, mode=0o600).get('ok'))
             for kind, _, p in files if kind == 'grown+chmod')
  ctx.metrics['chmods_while_home_down'] = done
  _bring_back(ctx, home)
  if not up:
    ctx.check(ctx.cl.mount(ctx.hosts[copy], timeout=120) is True,
              'the node with the copies has no mount although all are back')
  end = time.time() + 150
  while True:
    late, errs = look(range(n))
    if not late and not errs:
      break
    if time.time() > end:
      break
    time.sleep(5)
  ctx.check(not late and not errs, f'all nodes back: {len(late)} old: '
            f'{late[:4]}, {len(errs)} failed: {errs[:3]}; while the home was '
            f'down {len(old)} old: {old[:4]}')
  ctx.check(not old, f'{len(old)} old answers while the home was down: '
                     f'{old[:4]}')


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
  warned = [h for h in ctx.hosts if int(sh(
      h, f'tail -c +{size[h] + 1} {cl.run_dir}/logs/{h}.runtime.log | '
         f'grep -c "came back with an empty store"')[1].strip() or 0)]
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


def _check_listings(ctx, paths, when, may_fail):
  """The directories of `paths` (files that exist) and ctx.dir list on every
  node exactly the names they should. `may_fail`: or they fail.
  @return how many listings failed"""
  want = {}
  for p in paths:
    d, name = os.path.split(p)
    want.setdefault(d, set()).add(name)
  want[ctx.dir] = {os.path.basename(d) for d in want
                   if os.path.dirname(d) == ctx.dir}
  failed = 0
  for i in range(len(ctx.hosts)):
    for d, names in want.items():
      r = ctx.call(i, 'listdir', path=d, timeout=OP_DEADLINE)
      if not r.get('ok'):
        ctx.check(may_fail, f'{when}, node{i}: listing {d}: {r.get("err")}')
        failed += 1
        continue
      got = set(r['ret'])
      ctx.check(got == names, f'{when}, node{i}: {d} lacks '
                              f'{sorted(names - got)[:5]} and has too much '
                              f'{sorted(got - names)[:5]}, of {len(names)}')
  return failed


def _stop_and_start(ctx, i):
  """Kill node i and start it without --fresh."""
  _take_down(ctx, i)
  _bring_back(ctx, i)
  time.sleep(20)


def _create_everywhere(ctx, what, inos, prefix=None):
  """Create 40 files on every node, in a directory of its own, and add their
  inode numbers to `inos` ({path: number}). The directories' paths begin with
  `prefix` (default: they are in ctx.dir)."""
  for i in range(len(ctx.hosts)):
    d = f'{prefix or ctx.dir + "/"}{what}{i}'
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
  --fresh, each on every node of a new volume (#1595). --fresh also keeps the
  node from fetching its tables from their copies: directories it is home of
  must then fail, not turn up empty (#1745). A plain start must bring all of
  it back, but nothing deleted, and keep what was made in between."""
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
      kept = list(inos)[1::2]
      if discard:
        ctx.metrics[f'listings_failed_{lost}'] = _check_listings(
            ctx, kept, f'node{lost} started with --fresh', may_fail=True)
      # With --fresh, the table of ctx.dir may be out of reach: new ones in
      # "/", which has one.
      _create_everywhere(ctx, 'after', inos,
                         f'{ctx.dir}_' if discard else f'{ctx.dir}/')
      _all_distinct(ctx, inos)
      if discard:
        _stop_and_start(ctx, lost)
        # The old tables come back: nothing deleted with them, and nothing
        # made since the start with --fresh may be gone.
        kept += list(inos)[n * 40:]
        when = f'node{lost} started without --fresh'
        _check_listings(ctx, kept, when, may_fail=False)
        for i in range(n):
          for p in kept:
            got = ctx.call(i, 'stat', path=p, timeout=OP_DEADLINE)
            ctx.check(got.get('ok') and got['ret']['ino'] == inos[p],
                      f'{when}, node{i}: {p} was {inos[p]}, is {got}')
  finally:
    ctx.cl.extra_env.pop('CTP_LOG_LEVEL')


# What a node logs about who is up; the log itself carries no times.
_VIEW_LINES = 'marked as DEAD|REJOINED|too few to take over|no longer unreachable'


def _record_views(ctx, i, path):
  """Copy node i's log lines about who is up to `path` on that node, each with
  the time it was written, until _recorded_views (or for 15 minutes)."""
  log = ctx.cl.log_path(ctx.hosts[i], 'runtime')
  ctx.ok(i, 'sh', cmd=(
      f"setsid nohup timeout 900 bash -c 'tail -n0 -F {log} | "
      f"grep --line-buffered -E \"{_VIEW_LINES}\" | while IFS= read -r l; do "
      f"echo \"$(date +%s.%N) $l\"; done > {path}' "
      f"> /dev/null 2>&1 < /dev/null &"))


def _recorded_views(ctx, i, path):
  """End _record_views on node i. Returns its lines."""
  log = ctx.cl.log_path(ctx.hosts[i], 'runtime')
  return ctx.ok(i, 'sh', cmd=f"pkill -f '[t]ail -n0 -F {log}'; cat {path}; "
                             f"rm -f {path}")['out'].splitlines()


def _hear_late(ctx, slow, after):
  """Nodes `slow` do not reach a returning node until the first of them says
  that too few miss it to stand in for it. `after`: where each one's log was
  before the return. Returns when the link was made whole."""
  said = threading.Event()

  def watch(k):
    # Not through the agent: it is busy with this node's creates.
    log = ctx.cl.log_path(ctx.hosts[slow[k]], 'runtime')
    end = time.time() + 60
    while not said.is_set() and time.time() < end:
      rc, _ = sh(ctx.hosts[slow[k]], f'for i in 1 2 3 4 5; do '
                 f'tail -c +{after[k] + 1} {log} | '
                 "grep -q 'too few to take over' && exit 0; sleep 0.1; done; "
                 'exit 1', timeout=30)
      if rc == 0:
        said.set()

  try:
    parallel(watch, range(len(slow)))
  finally:
    healed = time.time()
    parallel(lambda i: ctx.cl.heal(ctx.hosts[i]), slow)
  return healed


def _names_at_return(ctx, rounds, hold=False, late=False):
  """Kill a node, bring it back while the others make names (op_make_names),
  and look for the names. Leaves counts in the metrics.
  hold: changes that a stand-in is about to make wait until the node is back
  (test hook).
  late: two nodes hear the returning node later than the third (four nodes).
  Returns the files that are gone 30 s later, and the failures.
  Every failure, and when each node saw the other go and return, is kept in
  <out>/<test>.json: a failure is explained by the views at that moment."""
  n = len(ctx.hosts)
  dirs = [ctx.p(f'ret_{k}') for k in range(16 * n)]
  _sh_until(ctx, 0, f'mkdir -p {" ".join(dirs)}', 'setup')
  lost, failed, total, record = [], [], 0, []
  for r in range(rounds):
    victim = n - 1 - r % 2
    others = [i for i in range(n) if i != victim]
    views = f'{ctx.cl.local_root}/views.{r}'
    for i in others:
      _record_views(ctx, i, views)
    logs = {i: _log_size(ctx, ctx.hosts[i]) for i in others}
    _take_down(ctx, victim)
    for i in others:
      ctx.check(_await_log(ctx, ctx.hosts[i],
                           rf'Node {victim} \(.*marked as DEAD', logs[i], 120),
                f'node{i} never held node{victim} dead')
    marks = {}
    # The victim's stand-in is among the late ones in every other round.
    slow = ([others[1], others[2]] if r % 2 == 0 else
            [others[0], others[2]]) if late else []
    for i in slow:
      sh(ctx.hosts[i], f'echo o{victim} > {ctx.cl.local_root}/test_partition')
    heard = [_log_size(ctx, ctx.hosts[i]) for i in slow]

    def back(_, victim=victim, marks=marks):
      time.sleep(8 if hold else 3)
      _bring_back(ctx, victim)
      marks['mounted'] = time.time()

    for i in others if hold else []:
      ctx.cl.hold_standin(ctx.hosts[i], 'row')
    make = lambda i, r=r: ctx.ok(i, 'make_names', dirs=dirs, tag=f'r{r}n{i}',
                                 secs=45, timeout=400)
    outs = parallel(lambda f: f[0](f[1]),
                    [(make, i) for i in others] +
                    ([(lambda a: _hear_late(ctx, *a),
                       (slow, heard))] if late else []) +
                    [(back, 0)])
    for i in others if hold else []:
      ctx.cl.hold_standin(ctx.hosts[i], None)
    for o in outs:
      if isinstance(o, Exception):
        raise o
    made = outs[:len(others)]
    total += sum(o[0] for o in made)
    failed += [[r, round(e[0] - marks['mounted'], 2)] + e[1:]
               for o in made for e in o[1]]
    record.append({'round': r, 'returning': victim, 'mounted': marks['mounted'],
                   'failed': {i: o[1] for i, o in zip(others, outs)},
                   'views': {i: _recorded_views(ctx, i, views)
                             for i in others},
                   'heard_late': [slow, outs[len(others)]] if late else None})
    with open(os.path.join(ctx.cl.run_dir, f'{ctx.name}.json'), 'w',
              encoding='utf-8') as f:
      json.dump(record, f, indent=1)
    if late:
      ctx.check(any('too few to take over' in x for i in slow
                    for x in record[-1]['views'][i]),
                f'round {r}: nodes {slow} did not hear node{victim} later '
                'than the others: nothing was tested')
    # The node that came back checks what the first of the others did.
    state = ctx.ok(others[0], 'names_state', timeout=120)
    checks = [(i, None) for i in others] + [(victim, state)]
    for when in ('at once', '30 s later'):
      bad = parallel(lambda c: ctx.ok(c[0], 'check_names', dirs=dirs,
                                      state=c[1], timeout=600), checks)
      for (i, _), b in zip(checks, bad):
        if isinstance(b, Exception):
          raise b
        for x in b[1]:
          x[1] = round(x[1] - marks['mounted'], 2)
          ctx.note(f'round {r}, {when}, node{i}: unlink said ENOENT: {x}')
        for x in b[0]:
          x[2] = round(x[2] - marks['mounted'], 2)  # s after the mount
          ctx.note(f'round {r}, {when}, node{i}: {x}')
          if when != 'at once':
            lost.append(x)
      if when == 'at once':
        time.sleep(30)
  ctx.metrics.update({'returns': rounds, 'made': total,
                      'failed': len(failed),
                      'eio': sum(e[3] == 'EIO' for e in failed),
                      'lost': len(lost), 'lost_fsynced':
                      sum(bool(x[4]) for x in lost)})
  for e in failed[:20]:
    ctx.note(f'failed: round {e[0]}, {e[1]} s after the mount, {e[2:]}')
  return lost, failed


@test('names_made_at_return', 'fault', min_nodes=3, redeploy_after=True,
      timeout=3000, needs_replication=True)
def t_names_made_at_return(ctx):
  """A killed node comes back while the others create files as fast as they
  can and remove half of them again, several times over. Every file whose
  create (and fsync) succeeded must be there with its content: soon after,
  and again 30 s later, which tells a name that is lost from one that is only
  late (#1683). No operation may fail either: they all start after the death
  was noticed, and wait while the nodes notice the return, each at its own
  time (#1757)."""
  rounds = int(os.environ.get('CLIO_SUITE_RETURN_ROUNDS', '4'))
  lost, failed = _names_at_return(ctx, rounds)
  ctx.check(not lost, f'{len(lost)} files whose create succeeded are gone or '
                      f'wrong: {lost[:5]}')
  ctx.check(not failed, f'{len(failed)} creates and unlinks failed: '
                        f'{failed[:5]}')


@test('create_waits_for_returning_home', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1500, needs_replication=True)
def t_create_waits_for_returning_home(ctx):
  """A stand-in is about to add a name to a directory when the directory's
  home comes back. The name must go to the home: made in the stand-in's
  cached copy, the create succeeds and the file is gone (#1683). Every
  operation must succeed, not only fail cleanly."""
  lost, failed = _names_at_return(ctx, 2, hold=True)
  ctx.check(not lost, f'{len(lost)} files whose create succeeded are gone or '
                      f'wrong: {lost[:5]}')
  ctx.check(not failed, f'{len(failed)} creates and unlinks failed: '
                        f'{failed[:5]}')


@test('create_while_views_differ', 'fault', min_nodes=4, max_nodes=4,
      redeploy_after=True, timeout=1500, needs_replication=True)
def t_create_while_views_differ(ctx):
  """A killed node comes back and one node hears it before the two others do.
  For those two its stand-in's right has ended and the node itself is still
  dead: operations must wait until they hear it, not fail (#1757)."""
  lost, failed = _names_at_return(ctx, 2, late=True)
  ctx.check(not lost, f'{len(lost)} files whose create succeeded are gone or '
                      f'wrong: {lost[:5]}')
  ctx.check(not failed, f'{len(failed)} creates and unlinks failed: '
                        f'{failed[:5]}')


def _standin_race(ctx, point, setup, held, at_home, more, check):
  """One operation of a stand-in is held at `point` (cl.hold_standin) while
  the node it stands in for comes back and works; then it goes on.
  setup(): makes what the test needs, all nodes up; returns its argument.
  held(arg): the operation, run while node n-1 is down. at_home(arg): changes
  made once it is back; the operation still waits. more(arg): changes after
  it went on. check(arg, when): run at the end, and again after another
  restart of that node, which then reads what is stored."""
  victim = len(ctx.hosts) - 1
  arg = setup()
  log = [_log_size(ctx, h) for h in ctx.hosts]
  _take_down(ctx, victim)
  for i in range(victim):
    ctx.check(_await_log(ctx, ctx.hosts[i],
                         rf'Node {victim} \(.*marked as DEAD', log[i], 120),
              f'node{i} never held node{victim} dead')
  time.sleep(5)
  for h in ctx.hosts[:victim]:
    ctx.cl.hold_standin(h, point)
  t_end = {}

  def run_held(_):
    r = held(arg)
    t_end['held'] = time.time()
    return r

  def rest(_):
    time.sleep(5)
    _bring_back(ctx, victim)
    time.sleep(12)  # every node has noticed
    at_home(arg)
    t_end['released'] = time.time()
    for h in ctx.hosts[:victim]:
      ctx.cl.hold_standin(h, None)

  try:
    outs = parallel(lambda f: f(None), [run_held, rest])
  finally:
    for h in ctx.hosts[:victim]:
      ctx.cl.hold_standin(h, None)
  for o in outs:
    if isinstance(o, Exception):
      raise o
  ctx.check(t_end['held'] > t_end['released'],
            f'the operation was not held at {point!r}: nothing was tested '
            f'(it returned {outs[0]})')
  time.sleep(3)
  more(arg)
  check(arg, 'after the return')
  _take_down(ctx, victim)
  time.sleep(3)
  _bring_back(ctx, victim)
  time.sleep(12)
  check(arg, 'after one more restart')


def _dirs_homed_on(ctx, node, want, prefix):
  """Make directories until `want` of them have their first block on `node`
  (as their files' inodes do); returns those."""
  found = []
  for k in range(40 * want):
    d = ctx.p(f'{prefix}_{k}')
    ctx.ok(0, 'sh', cmd=f'mkdir {d} && touch {d}/probe')
    if inode_home(ctx, 0, f'{d}/probe') == node:
      found.append(d)
      if len(found) == want:
        return found
  return ctx.check(False, f'no {want} directories homed on node{node}')


def _touch_many(ctx, i, want, d, tag, count, fsync=False):
  """Create d/<tag>_1 .. _<count> on node i and add them to want[d].
  fsync: the files and the directory, before returning."""
  names = f'{d}/{tag}_{{1..{count}}}'
  r = ctx.ok(i, 'sh', cmd=f'touch {names}' +
             (f' && sync {names} {d}' if fsync else ''), timeout=120)
  ctx.check(r['rc'] == 0, f'node{i}: creating {tag}_* failed: {r["err"]}')
  want[d] |= {f'{tag}_{x}' for x in range(1, count + 1)}


def _check_listed(ctx, want, when):
  """Every node lists exactly want[d] in each directory d."""
  for i in range(len(ctx.hosts)):
    for d, names in want.items():
      have = set(ctx.ok(i, 'listdir', path=d))
      ctx.check(have == names,
                f'{when}, node{i}: {d} misses {len(names - have)}: '
                f'{sorted(names - have)[:50]}; and has {len(have - names)} '
                f'extra: {sorted(have - names)[:50]}')


@test('load_waits_for_returning_home', 'fault', min_nodes=4,
      redeploy_after=True, timeout=900, needs_replication=True)
def t_load_waits_for_returning_home(ctx):
  """A stand-in is about to read a directory block when the other nodes hear
  the block's home again and it does not yet: it may no longer stand in. A
  create that waits for the block must wait for the home, not fail (#1839)."""
  victim, standin, t_end = len(ctx.hosts) - 1, 0, {}
  d = _dirs_homed_on(ctx, victim, 1, 'ld')[0]
  log = [_log_size(ctx, h) for h in ctx.hosts]
  _take_down(ctx, victim)
  for i in range(victim):
    ctx.check(_await_log(ctx, ctx.hosts[i],
                         rf'Node {victim} \(.*marked as DEAD', log[i], 120),
              f'node{i} never held node{victim} dead')
  time.sleep(5)
  link = f'{ctx.cl.local_root}/test_partition'
  heard = _log_size(ctx, ctx.hosts[standin])
  sh(ctx.hosts[standin], f'echo o{victim} > {link}')
  ctx.cl.hold_standin(ctx.hosts[standin], 'load')

  def create(_):
    # On the stand-in: another node that looks up the name there asks again.
    r = ctx.ok(standin, 'sh', cmd=f'touch {d}/new', timeout=200)
    t_end['created'] = time.time()
    return r

  def back(_):
    time.sleep(5)
    _bring_back(ctx, victim)

  def release(_):
    # All on the node itself: its right ends for good seconds after the line
    # (IpcManager::ReturnWaitSec), and elsewhere the log shows late (NFS).
    log = ctx.cl.log_path(ctx.hosts[standin], 'runtime')
    hold = f'{ctx.cl.local_root}/test_standin'
    rc, _ = sh(ctx.hosts[standin], 'for i in $(seq 800); do '
               f'tail -c +{heard + 1} {log} | '
               f"grep -q 'too few to take over' && rm -f {hold} && exit 0; "
               'sleep 0.1; done; exit 1', timeout=120)
    t_end['released'] = time.time()
    time.sleep(1)
    ctx.cl.heal(ctx.hosts[standin])
    return rc == 0

  try:
    made, _, said = parallel(lambda f: f(None), [create, back, release])
  finally:
    ctx.cl.hold_standin(ctx.hosts[standin], None)
    ctx.cl.heal(ctx.hosts[standin])
  for o in (made, _, said):
    if isinstance(o, Exception):
      raise o
  ctx.check(said and t_end['created'] > t_end['released'],
            'the create did not wait for a stand-in that lost its right: '
            'nothing was tested')
  ctx.check(made['rc'] == 0, f'the create fails: {made["err"]}')
  # A client repeats a lookup that fails, which hides it; a create it does not.
  rc, gave_up = sh(ctx.hosts[standin],
                   f"tail -c +{heard + 1} "
                   f"{ctx.cl.log_path(ctx.hosts[standin], 'runtime')} | "
                   "grep -a 'loading inode-table block .* fails'", timeout=30)
  ctx.check(rc != 0, f'the stand-in gave up on a block: {gave_up}')
  _check_listed(ctx, {d: {'probe', 'new'}}, 'after the return')


@test('split_waits_for_returning_home', 'fault', min_nodes=4,
      redeploy_after=True, timeout=1500, needs_replication=True)
def t_split_waits_for_returning_home(ctx):
  """A stand-in splits a full directory block; its home comes back before the
  split is written, and takes new names. The stand-in must not write its
  older block over them (#1683)."""
  victim, want = len(ctx.hosts) - 1, {}

  def setup():
    d = _dirs_homed_on(ctx, victim, 1, 'sp')[0]
    want[d] = {'probe'}
    # One more splits it (dir_split_entries 1024).
    _touch_many(ctx, 0, want, d, 'old', 1023)
    return d

  def held(d):
    _touch_many(ctx, 1, want, d, 'splits', 1)

  _standin_race(ctx, 'split', setup, held,
                lambda d: _touch_many(ctx, 2, want, d, 'home', 20),
                lambda d: _touch_many(ctx, 2, want, d, 'later', 20),
                lambda d, when: _check_listed(ctx, want, when))


@test('late_split_after_return', 'fault', min_nodes=4, redeploy_after=True,
      timeout=1500, needs_replication=True)
def t_late_split_after_return(ctx):
  """A stand-in splits a directory block, and the new half is still on its way
  to that half's own home when the block's home comes back, splits the block
  itself and takes new names, fsynced ones too, and removes old ones. The late
  half must not replace the newer one: names would be gone, and removed ones
  back (#1768)."""
  n, want = len(ctx.hosts), {}
  victim, standin = n - 1, 0

  def setup():
    # The new half (block 1) lives on neither of the two.
    dirs = [d for d in _dirs_homed_on(ctx, victim, 12, 'ls')
            if blob_hash(*tag_of_ino(ctx.ok(0, 'stat', path=d)['ino']),
                         'd.1') % n not in (victim, standin)]
    ctx.check(dirs, 'no directory whose second block is on a third node')
    want[dirs[0]] = {'probe'}
    # One more splits it (dir_split_entries 1024).
    _touch_many(ctx, 0, want, dirs[0], 'old', 1023)
    return dirs[0]

  def at_home(d):
    _touch_many(ctx, 2, want, d, 'home', 40)
    _touch_many(ctx, 2, want, d, 'synced', 40, fsync=True)
    gone = [f'old_{x}' for x in range(1, 41)]
    ctx.ok(2, 'sh', cmd=f'cd {d} && rm {" ".join(gone)}', timeout=120)
    want[d] -= set(gone)

  _standin_race(ctx, 'install', setup,
                lambda d: _touch_many(ctx, 1, want, d, 'splits', 1), at_home,
                lambda d: _touch_many(ctx, 2, want, d, 'later', 20),
                lambda d, when: _check_listed(ctx, want, when))


@test('truncate_waits_for_returning_home', 'fault', min_nodes=4,
      redeploy_after=True, timeout=1500, needs_replication=True)
def t_truncate_waits_for_returning_home(ctx):
  """A stand-in truncates files; their home comes back, and loads them,
  before the new size is recorded. Every truncate that succeeded must hold on
  every node (#1683)."""
  victim, size, cut = len(ctx.hosts) - 1, 200000, 1000

  def setup():
    dirs = _dirs_homed_on(ctx, victim, 4, 'tr')
    files = [f'{d}/f{x}' for d in dirs for x in range(4)]
    for p in files:
      ctx.ok(0, 'write_file', path=p, size=size, seed=5, fsync=True)
    return files

  def open_trunc(files):  # not through the mount, which truncates again
    names = [p[len(ctx.cl.mnt):] for p in files]
    rc, out = sh(ctx.hosts[1], f'{ctx.cl.env_prefix()} {ctx.cl.bin_dir}/'
                 f'hfs_open_trunc 560.0 {" ".join(names)}', timeout=200)
    done = re.findall(r'^rc=(-?\d+) (\S+)', out, re.M)
    ctx.check(rc == 0 and len(done) == len(files),
              f'hfs_open_trunc: {out[-500:]}')
    return [d for d in done if d[0] != '0']

  def held(files):
    many = lambda i, paths, trunc: ctx.ok(
        i, 'truncate_many', paths=paths, size=cut, trunc=trunc, timeout=200)
    outs = parallel(lambda f: f(), [lambda: many(0, files[::2], False),
                                    lambda: many(1, files[1::4], True),
                                    lambda: open_trunc(files[3::4])])
    for o in outs:
      if isinstance(o, Exception):
        raise o
    ctx.check(not any(outs), f'truncates failed: {outs}')

  def look(files):
    for i in (2, victim):
      for p in files:
        ctx.ok(i, 'stat', path=p)

  def check(files, when):
    for i in range(len(ctx.hosts)):
      wrong = []
      for x, p in enumerate(files):
        r = ctx.ok(i, 'verify_file', path=p, size=cut if x % 2 == 0 else 0,
                   seed=5)
        if not r['ok']:
          wrong.append((p, r['size']))
      ctx.check(not wrong, f'{when}, node{i}: {len(wrong)} truncated files '
                           f'have the wrong size or content: {wrong[:4]}')

  _standin_race(ctx, 'size', setup, held, look, lambda _: None, check)


@test('standin_restart_keeps_changes', 'fault', min_nodes=3,
      redeploy_after=True, timeout=900, needs_replication=True)
def t_standin_restart_keeps_changes(ctx):
  """Files are changed while the owner of their page is down, and the node that
  takes the changes restarts before the owner is back. With the default
  configuration it still hands them back: no handoff_log_path is set, so the
  list is next to the core's metadata log (#1801)."""
  owner, standin, writer = 0, 1, 2
  size, cl = 65536, ctx.cl
  ctx.ok(writer, 'makedirs', path=ctx.dir)
  files = []
  for k in range(300):
    p = ctx.p(f'f{k}')
    ctx.ok(writer, 'write_file', path=p, size=size, seed=1, fsync=True)
    ino = ctx.ok(writer, 'stat', path=p)['ino']
    if page_owner(ino, 0, len(ctx.hosts)) == owner:
      files.append(p)
    if len(files) == 8:
      break
  ctx.check(files, f'no page is owned by node{owner}')

  def kill(i):
    cl.kill_fuse(ctx.hosts[i])
    cl.kill_runtime(ctx.hosts[i])

  def start(i):
    h = ctx.hosts[i]
    cl.start_runtime(h)
    ctx.check(cl.runtime_up(h) is True, f'node{i}: runtime did not start')
    ctx.check(cl.mount(h, timeout=300) is True, f'node{i}: no mount')
    cl.agents.pop(h, None)
  kill(owner)
  time.sleep(40)
  for p in files:
    h = ctx.ok(writer, 'open', path=p, flags='rw')
    ctx.ok(writer, 'fpwrite', h=h, off=0, length=size, seed=2)
    ctx.ok(writer, 'fsync', h=h)
    ctx.ok(writer, 'close', h=h)
  kill(standin)
  time.sleep(5)
  start(standin)
  time.sleep(10)
  start(owner)
  old, end = [True], time.time() + 60
  while old and time.time() < end:
    time.sleep(3)
    old = [(i, p) for i in range(len(ctx.hosts)) for p in files
           if not ctx.call(i, 'verify_file', path=p, size=size,
                           seed=2).get('ok')]
  ctx.check(not old, f'{len(old)} reads without the fsynced change a minute '
                     f'after all nodes are back: (node, file) {old[:4]}')


@test('late_handback_is_seen', 'fault', min_nodes=3, redeploy_after=True,
      timeout=900, needs_replication=True)
def t_late_handback_is_seen(ctx):
  """Files are changed in place while the owner of their page is down. It
  returns while the node that took the changes is down, and the files are read.
  Once that node is back too, every node must read the changes: the owner had
  them on its disk, and served what its caches held from before (#1801).
  Until then it may refuse its data, and with it the root directory: no mount
  there before that node is back."""
  owner, standin, writer = 0, 1, 2
  size, cl = 65536, ctx.cl
  ctx.ok(writer, 'makedirs', path=ctx.dir)
  files = []
  for k in range(300):
    p = ctx.p(f'f{k}')
    ctx.ok(writer, 'write_file', path=p, size=size, seed=1, fsync=True)
    ino = ctx.ok(writer, 'stat', path=p)['ino']
    if page_owner(ino, 0, len(ctx.hosts)) == owner:
      files.append(p)
    if len(files) == 8:
      break
  ctx.check(files, f'no page is owned by node{owner}')

  def start(i, mount=True):
    h = ctx.hosts[i]
    cl.start_runtime(h)
    ctx.check(cl.runtime_up(h) is True, f'node{i}: runtime did not start')
    if mount:
      ctx.check(cl.mount(h, timeout=300) is True, f'node{i}: no mount')
    cl.agents.pop(h, None)

  def kill(i):
    cl.kill_fuse(ctx.hosts[i])
    cl.kill_runtime(ctx.hosts[i])
  kill(owner)
  time.sleep(40)
  for p in files:
    h = ctx.ok(writer, 'open', path=p, flags='rw')
    ctx.ok(writer, 'fpwrite', h=h, off=0, length=size, seed=2)
    ctx.ok(writer, 'fsync', h=h)
    ctx.ok(writer, 'close', h=h)
  kill(standin)
  time.sleep(5)
  start(owner, mount=False)
  time.sleep(30)  # it stops waiting for the other's list
  old = []
  for p in files:
    r = ctx.call(writer, 'verify_file', path=p, size=size, seed=2)
    if r.get('wrong'):  # an error is fine
      old.append(p)
  ctx.check(not old, f'older data without an error: {old[:4]}')
  start(standin)
  ctx.check(cl.mount(ctx.hosts[owner], timeout=300) is True,
            f'node{owner}: no mount')
  cl.agents.pop(ctx.hosts[owner], None)
  old, end = [True], time.time() + 60
  while old and time.time() < end:
    time.sleep(3)
    old = [(i, p) for i in range(len(ctx.hosts)) for p in files
           if not ctx.call(i, 'verify_file', path=p, size=size,
                           seed=2).get('ok')]
  ctx.check(not old, f'{len(old)} reads without the fsynced change a minute '
                     f'after all nodes are back: (node, file) {old[:4]}')


def _refuse_files(ctx, name, owner, writer, count, size=65536):
  """`count` fsynced files whose first page `owner` owns, content seed 1."""
  files = []
  for k in range(400):
    p = ctx.p(f'{name}{k}')
    ctx.ok(writer, 'write_file', path=p, size=size, seed=1, fsync=True)
    ino = ctx.ok(writer, 'stat', path=p)['ino']
    if page_owner(ino, 0, len(ctx.hosts)) == owner:
      files.append(p)
    if len(files) == count:
      return files
  raise AssertionError(f'too few pages owned by node{owner}')


def _refuse_change(ctx, node, files, seed, size=65536):
  """Overwrite the files in place and fsync; every step must work."""
  for p in files:
    h = ctx.ok(node, 'open', path=p, flags='rw')
    ctx.ok(node, 'fpwrite', h=h, off=0, length=size, seed=seed)
    ctx.ok(node, 'fsync', h=h)
    ctx.ok(node, 'close', h=h)


def _refuse_start(ctx, i, mount=True, timeout=300):
  """Start node i. A refusing node's mount may fail: wait `timeout` seconds
  for it and tell whether it is up."""
  h, cl = ctx.hosts[i], ctx.cl
  cl.start_runtime(h)
  ctx.check(cl.runtime_up(h) is True, f'node{i}: runtime did not start')
  cl.agents.pop(h, None)
  return cl.mount(h, timeout=timeout) is True if mount else None


def _refuse_wrong(ctx, nodes, files, seed, size=65536):
  """Reads that succeed with other content than `seed`, and reads that fail.
  Small reads, which shm_hash keeps in its shared cache, and large ones.
  @return (wrong, failed), lists of (node, file)"""
  wrong, failed = [], []
  for i in nodes:
    for k, p in enumerate(files):
      r = ctx.call(i, 'verify_file', path=p, size=size, seed=seed,
                   chunk=4096 if k % 2 == 0 else 1 << 20)
      if not r.get('ok'):
        (wrong if r.get('wrong') else failed).append((i, p))
  return wrong, failed


def _refuse_all_right(ctx, files, seed, what, timeout=90):
  """Every node reads `seed` in every file within `timeout` seconds."""
  end = time.time() + timeout
  while True:
    wrong, failed = _refuse_wrong(ctx, range(len(ctx.hosts)), files, seed)
    if not wrong and not failed:
      return
    ctx.check(time.time() < end, f'{what}: {len(wrong)} wrong reads '
              f'{wrong[:3]}, {len(failed)} failed {failed[:3]}')
    time.sleep(3)


def _refuse_kill(ctx, i):
  ctx.cl.kill_fuse(ctx.hosts[i])
  ctx.cl.kill_runtime(ctx.hosts[i])


@test('returned_node_refuses', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1500, needs_replication=True)
def t_returned_node_refuses(ctx):
  """Files are changed while the owner of their page is down. It returns while
  the node that took the changes is down. No read may show the old content,
  also not after another restart of the owner, and once that node is back
  every node reads the changes (#1801)."""
  owner, standin, writer = 0, 1, 2
  ctx.ok(writer, 'makedirs', path=ctx.dir)
  files = _refuse_files(ctx, 'f', owner, writer, 8)
  _refuse_kill(ctx, owner)
  time.sleep(40)
  _refuse_change(ctx, writer, files, 2)
  _refuse_kill(ctx, standin)
  time.sleep(5)
  for turn in ('first start', 'second start'):
    size = _log_size(ctx, ctx.hosts[owner])
    up = _refuse_start(ctx, owner)
    nodes = [owner, writer] if up else [writer]
    end = time.time() + 45
    while time.time() < end:
      wrong, _ = _refuse_wrong(ctx, nodes, files, 2)
      ctx.check(not wrong, f'{turn}: old content was read: {wrong[:4]}')
      time.sleep(2)
    ctx.check(_await_log(ctx, ctx.hosts[owner], r'refuses its data.*node 1',
                         size, 30), f'{turn}: the log does not name node 1')
    if turn == 'first start':
      _refuse_kill(ctx, owner)
      time.sleep(5)
  _refuse_start(ctx, standin)
  if not up:
    ctx.check(ctx.cl.mount(ctx.hosts[owner], timeout=120) is True,
              'the owner has no mount although all nodes are back')
  _refuse_all_right(ctx, files, 2, 'all nodes back')
  _refuse_change(ctx, owner, files, 3)
  _refuse_all_right(ctx, files, 3, 'changed after the return', 30)


@test('one_node_missing_at_start', 'fault', min_nodes=3, redeploy_after=True,
      timeout=2400, needs_replication=True)
def t_one_node_missing_at_start(ctx):
  """After a clean stop of all nodes, one node stays away. No node holds
  changes for another, so the others start and serve everything; and what they
  change for the missing one reaches it when it returns (#1801)."""
  n = len(ctx.hosts)
  ctx.ok(0, 'makedirs', path=ctx.dir)
  files = [_refuse_files(ctx, f'o{o}_', o, 0, 3) for o in range(n)]
  every = [p for f in files for p in f]
  seed = 1
  for missing in range(n):
    for h in ctx.hosts:
      ctx.cl.unmount(h)
    for h in ctx.hosts:
      ctx.cl.stop_runtime(h)
    here = [i for i in range(n) if i != missing]
    for i in here:
      _refuse_start(ctx, i, mount=False)
    for i in here:
      ctx.check(ctx.cl.mount(ctx.hosts[i], timeout=300) is True,
                f'node{i} has no mount while node{missing} is missing')
    end = time.time() + 60
    while True:
      wrong, failed = _refuse_wrong(ctx, here, every, seed)
      ctx.check(not wrong, f'node{missing} missing: old: {wrong[:4]}')
      if not failed:
        break
      ctx.check(time.time() < end, f'node{missing} missing: {len(failed)} '
                                   f'reads fail after a minute: {failed[:4]}')
      time.sleep(3)
    seed += 1
    _refuse_change(ctx, here[0], every, seed)
    ctx.check(_refuse_start(ctx, missing), f'node{missing}: no mount')
    _refuse_all_right(ctx, every, seed, f'node{missing} back')


@test('give_up_missing_node', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1500, needs_replication=True)
def t_give_up_missing_node(ctx):
  """An operator tells a refusing node to go on without the missing one. It
  serves its older copies. When the missing node does return, its changes count
  where nothing was changed since; elsewhere they are kept aside and the log
  says so (#1801)."""
  owner, standin, writer = 0, 1, 2
  cl = ctx.cl
  ctx.ok(writer, 'makedirs', path=ctx.dir)
  files = _refuse_files(ctx, 'f', owner, writer, 8)
  _refuse_kill(ctx, owner)
  time.sleep(40)
  _refuse_change(ctx, writer, files, 2)
  _refuse_kill(ctx, standin)
  time.sleep(5)
  h = ctx.hosts[owner]
  size = _log_size(ctx, h)
  up = _refuse_start(ctx, owner)
  ctx.check(_await_log(ctx, h, 'refuses its data', size, 60),
            'the owner does not refuse')
  give_up = (f'{cl.env_prefix()} timeout 60 {cl.bin_dir}/clio_run pool give-up '
             '561.0 ')
  rc, out = sh(h, give_up + str(writer), timeout=80)
  ctx.check(rc != 0, f'gave up a node that is up: {out[-200:]}')
  rc, out = sh(h, give_up + str(standin), timeout=80)
  ctx.check(rc == 0, f'give-up failed: {out[-300:]}')
  if not up:
    ctx.check(cl.mount(h, timeout=120) is True, 'no mount after give-up')
  end = time.time() + 60
  while True:
    _, failed = _refuse_wrong(ctx, [owner, writer], files, 1)
    if not failed:
      break
    ctx.check(time.time() < end, f'reads still fail after give-up: {failed}')
    time.sleep(3)
  mine, theirs = files[:4], files[4:]
  _refuse_change(ctx, writer, mine, 3)
  size = _log_size(ctx, h)
  _refuse_start(ctx, standin)
  _refuse_all_right(ctx, mine, 3, 'changed after give-up')
  _refuse_all_right(ctx, theirs, 2, 'not changed after give-up')
  ctx.check(_await_log(ctx, h, r'the other one is kept as blob', size, 60),
            'no word of the refused versions in the log')


def _refuse_old_names(ctx, nodes, dirs):
  """Directories and inodes that are shown as they were before the changes of
  t_returned_node_refuses_names, and calls that fail.
  @return (old, failed), lists of (node, what)"""
  old, failed = [], []
  asked = [('listdir', '', lambda v: v == ['b', 'c', 'moved', 'new']),
           ('stat', '/b', lambda v: v['mode'] & 0o777 == 0o600),
           ('stat', '/c', lambda v: v['size'] == 100)]
  for i in nodes:
    for d in dirs:
      for op, name, right in asked:
        r = ctx.call(i, op, path=d + name)
        if not r.get('ok'):
          failed.append((i, op, d + name))
        elif not right(r['ret']):
          old.append((i, op, d + name, r['ret']))
      for name, there in (('/a', False), ('/moved', True), ('/new', True)):
        # lexists() hides errors, so ask for the entry itself.
        r = ctx.call(i, 'stat', path=d + name)
        missing = not r.get('ok') and 'ENOENT' in str(r.get('err'))
        if missing if there else r.get('ok'):
          old.append((i, 'stat', d + name, r.get('err')))
        elif not r.get('ok') and not missing:
          failed.append((i, 'stat', d + name))
  return old, failed


@test('returned_node_refuses_names', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1500, needs_replication=True)
def t_returned_node_refuses_names(ctx):
  """Like returned_node_refuses, for directories and inodes: while a node is
  down, files are created, renamed, given another mode and cut. It returns
  while its stand-in is down. No node may show the state from before the
  changes, and with all nodes back everything is there (#1801)."""
  owner, standin, writer = 0, 1, 2
  dirs = [ctx.p(f'd{k}') for k in range(24)]
  for d in dirs:
    ctx.ok(writer, 'makedirs', path=d)
    for name in 'abc':
      ctx.ok(writer, 'write_file', path=f'{d}/{name}', size=5000, seed=1,
             fsync=True)
  _refuse_kill(ctx, owner)
  time.sleep(40)
  for d in dirs:
    ctx.ok(writer, 'rename', src=f'{d}/a', dst=f'{d}/moved')
    ctx.ok(writer, 'write_file', path=f'{d}/new', size=10, seed=1, fsync=True)
    ctx.ok(writer, 'chmod', path=f'{d}/b', mode=0o600)
    ctx.ok(writer, 'truncate', path=f'{d}/c', size=100)
  ctx.ok(writer, 'sh', cmd=f'sync -f {ctx.dir}')
  _refuse_kill(ctx, standin)
  time.sleep(5)
  up = _refuse_start(ctx, owner)
  end = time.time() + 45
  while time.time() < end:
    old, _ = _refuse_old_names(ctx, [owner, writer] if up else [writer], dirs)
    ctx.check(not old, f'{len(old)} old answers while the stand-in is down: '
                       f'{old[:4]}')
  _refuse_start(ctx, standin)
  if not up:
    ctx.check(ctx.cl.mount(ctx.hosts[owner], timeout=120) is True,
              'the owner has no mount although all nodes are back')
  end = time.time() + 90
  while True:
    old, failed = _refuse_old_names(ctx, range(len(ctx.hosts)), dirs)
    if not old and not failed:
      break
    ctx.check(time.time() < end, f'all nodes back: {len(old)} old answers '
              f'{old[:3]}, {len(failed)} failed {failed[:3]}')
    time.sleep(3)


def _wrong_listings(ctx, nodes, want):
  """Listings that succeed but lack a name of want[d], or show another one.
  @return (wrong, failed): [(node, d, missing, extra)], [(node, d)]"""
  wrong, failed = [], []
  for i in nodes:
    for d, names in want.items():
      r = ctx.call(i, 'listdir', path=d)
      if not r.get('ok'):
        failed.append((i, d))
      elif set(r['ret']) != names:
        have = set(r['ret'])
        wrong.append((i, d, sorted(names - have), sorted(have - names)))
  return wrong, failed


def _all_listed(ctx, want, what, timeout=120):
  """Every node lists exactly want[d] in each d within `timeout` seconds."""
  end = time.time() + timeout
  while True:
    wrong, failed = _wrong_listings(ctx, range(len(ctx.hosts)), want)
    if not wrong and not failed:
      return
    ctx.check(time.time() < end, f'{what}: {len(wrong)} wrong listings '
              f'{wrong[:3]}, {len(failed)} failed {failed[:3]}')
    time.sleep(3)


@test('second_outage_same_standin', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1500, needs_replication=True)
def t_second_outage_same_standin(ctx):
  """The home of some directories is cut off twice, and no node dies. Between
  the two, names are made and removed at the home and synced. In the second
  outage the stand-in must serve the directories as the home left them, not as
  it served them in the first (#1594)."""
  home = len(ctx.hosts) - 1
  others = range(home)
  want = {d: {'probe'} for d in _dirs_homed_on(ctx, home, 4, 'so')}

  def add(i, tag):
    for d in want:
      _sh_until(ctx, i, f"bash -c 'for k in 1 2 3; do echo 1 > {d}/{tag}_$k && "
                        f"sync {d}/{tag}_$k || exit 1; done; sync {d}'",
                f'creating {tag}')
      want[d] |= {f'{tag}_{k}' for k in (1, 2, 3)}

  def second():
    wrong, _ = _wrong_listings(ctx, others, want)
    ctx.check(not wrong, f'second outage: {len(wrong)} old listings: '
                         f'{wrong[:3]}')
    add(0, 'second')

  _held_dead_and_back(ctx, home, lambda: add(0, 'first'))
  _all_listed(ctx, want, 'after the first outage')
  for d in want:
    gone = [f'{d}/first_{k}' for k in (1, 2)]
    _sh_until(ctx, home, f"bash -c 'rm -f {gone[0]} {gone[1]} && sync {d}'",
              'removing')
    want[d] -= {'first_1', 'first_2'}
  add(home, 'between')
  _held_dead_and_back(ctx, home, second)
  _all_listed(ctx, want, 'after the second outage')


@test('names_of_a_dead_standin', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1500, needs_replication=True)
def t_names_of_a_dead_standin(ctx):
  """The home of some directories is cut off but keeps running. Files are made
  through its stand-in and synced, the stand-in is killed, and the link is
  back. No node may list the directories without those files; an error is
  fine. Once the stand-in is back every node has them, and whatever the home
  took meanwhile (#1567)."""
  n = len(ctx.hosts)
  home = n - 1
  standin, writer = (home + 1) % n, (home + 2) % n
  want = {d: {'probe'} for d in _dirs_homed_on(ctx, home, 4, 'ds')}

  def outage():
    for d in want:
      _sh_until(ctx, writer,
                f"bash -c 'for k in 1 2 3 4 5; do echo 1 > {d}/held_$k && "
                f"sync {d}/held_$k || exit 1; done; sync {d}'", 'creating')
      want[d] |= {f'held_{k}' for k in range(1, 6)}
    _take_down(ctx, standin)

  _cut_off_and_heal(ctx, home, [i for i in range(n) if i != home], outage)
  up = [i for i in range(n) if i != standin]
  end, made = time.time() + 60, 0
  while time.time() < end:
    wrong, _ = _wrong_listings(ctx, up, want)
    ctx.check(not wrong, f'{len(wrong)} listings lack synced files while the '
                         f'stand-in is down: {wrong[:3]}')
    for d in want:
      r = ctx.call(home, 'write_file', path=f'{d}/late_{made}', size=10,
                   seed=1, fsync=True)
      if r.get('ok'):
        want[d].add(f'late_{made}')
      elif ctx.call(home, 'stat', path=f'{d}/late_{made}').get('ok'):
        want[d].add(f'late_{made}')  # failed after the name was made
    made += 1
    time.sleep(3)
  ctx.note(f'{sum(len(w) for w in want.values()) - 6 * len(want)} files made '
           f'at the home while its stand-in was down')
  _bring_back(ctx, standin)
  _all_listed(ctx, want, 'all nodes back')


@test('refuses_in_every_start_order', 'fault', min_nodes=3,
      redeploy_after=True, timeout=2400, needs_replication=True)
def t_refuses_in_every_start_order(ctx):
  """Files are changed while the owner of their page is down, then every node
  goes down. They start again with one node missing at first, each in turn:
  the owner, the one with the changes, and the one that only noted them. No
  read may show the old content, and with all nodes back every node reads the
  changes (#1801)."""
  owner, standin, writer = 0, 1, 2
  n = len(ctx.hosts)
  ctx.ok(writer, 'makedirs', path=ctx.dir)
  files = _refuse_files(ctx, 'f', owner, writer, 6)
  seed = 1
  for last in (standin, writer, owner):
    _refuse_kill(ctx, owner)
    time.sleep(40)
    seed += 1
    _refuse_change(ctx, writer, files, seed)
    for i in range(1, n):
      _refuse_kill(ctx, i)
    time.sleep(5)
    first = [i for i in range(n) if i != last]
    for i in first:
      _refuse_start(ctx, i, mount=False)
    up = [i for i in first
          if ctx.cl.mount(ctx.hosts[i], timeout=60) is True]
    end = time.time() + 40
    while time.time() < end:
      wrong, _ = _refuse_wrong(ctx, up, files, seed)
      ctx.check(not wrong, f'node{last} missing: old content was read: '
                           f'{wrong[:4]}')
      time.sleep(3)
    _refuse_start(ctx, last)
    for i in range(n):
      if i != last and i not in up:
        ctx.check(ctx.cl.mount(ctx.hosts[i], timeout=120) is True,
                  f'node{i} has no mount although all nodes are back')
    _refuse_all_right(ctx, files, seed, f'started without node{last}')


@test('refuses_after_noting_node_lost_disk', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1500, needs_replication=True)
def t_refuses_after_noting_node_lost_disk(ctx):
  """Files are changed while the owner of their page is down. The node that
  noted who has the changes comes back with an empty disk, then the one with
  the changes goes down. The owner must still refuse (#1801)."""
  owner, standin, noted = 0, 1, 2
  ctx.ok(standin, 'makedirs', path=ctx.dir)
  files = _refuse_files(ctx, 'f', owner, standin, 6)
  _refuse_kill(ctx, owner)
  time.sleep(40)
  _refuse_change(ctx, standin, files, 2)
  _refuse_kill(ctx, noted)
  ctx.cl.wipe(ctx.hosts[noted])
  time.sleep(5)
  # It can't be mounted yet: its own data has its only copy on the owner.
  _refuse_start(ctx, noted, mount=False)
  time.sleep(40)
  _refuse_kill(ctx, standin)
  time.sleep(5)
  size = _log_size(ctx, ctx.hosts[owner])
  _refuse_start(ctx, owner, mount=False)
  up = [i for i in (owner, noted)
        if ctx.cl.mount(ctx.hosts[i], timeout=60) is True]
  end = time.time() + 40
  while time.time() < end:
    wrong, _ = _refuse_wrong(ctx, up, files, 2)
    ctx.check(not wrong, f'old content was read: {wrong[:4]}')
    time.sleep(3)
  ctx.check(_await_log(ctx, ctx.hosts[owner], r'refuses its data.*node 1',
                       size, 30), 'the log does not name node 1')
  _refuse_start(ctx, standin)
  for i in (owner, noted):
    if i not in up:
      ctx.check(ctx.cl.mount(ctx.hosts[i], timeout=120) is True,
                f'node{i} has no mount although all nodes are back')
  _refuse_all_right(ctx, files, 2, 'all nodes back')


@test('changes_lost_with_standins_disk', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1500, needs_replication=True)
def t_changes_lost_with_standins_disk(ctx):
  """Files are changed while the owner of their page is down, and the node with
  the changes loses its disk. The owner must not pass off its older copies as
  the files: it refuses, although every node is up, until an operator gives
  the changes up. Then it serves, also after another restart (#1801)."""
  owner, standin, writer = 0, 1, 2
  cl = ctx.cl
  ctx.ok(writer, 'makedirs', path=ctx.dir)
  files = _refuse_files(ctx, 'f', owner, writer, 6)
  _refuse_kill(ctx, owner)
  time.sleep(40)
  _refuse_change(ctx, writer, files, 2)
  _refuse_kill(ctx, standin)
  cl.wipe(ctx.hosts[standin])
  time.sleep(5)
  h = ctx.hosts[owner]
  size = _log_size(ctx, h)
  up = _refuse_start(ctx, owner)
  up1 = _refuse_start(ctx, standin)
  nodes = [writer] + [owner] * up + [standin] * up1
  end = time.time() + 40
  while time.time() < end:
    wrong, _ = _refuse_wrong(ctx, nodes, files, 2)
    ctx.check(not wrong, f'old content was read: {wrong[:4]}')
    time.sleep(3)
  ctx.check(_await_log(ctx, h, r'refuses its data.*node 1', size, 30),
            'the log does not name node 1')
  rc, out = sh(h, f'{cl.env_prefix()} timeout 60 {cl.bin_dir}/clio_run pool '
                  f'give-up 561.0 {standin}', timeout=80)
  ctx.check(rc == 0, f'give-up failed: {out[-300:]}')
  for i, there in ((owner, up), (standin, up1)):
    if not there:
      ctx.check(cl.mount(ctx.hosts[i], timeout=120) is True,
                f'node{i} has no mount after give-up')
  _refuse_all_right(ctx, files, 1, 'given up')
  time.sleep(10)  # the emptied node looks for the volume's records again
  _refuse_change(ctx, writer, files, 3)
  time.sleep(5)
  _refuse_kill(ctx, owner)
  time.sleep(5)
  ctx.check(_refuse_start(ctx, owner), 'no mount after another restart')
  _refuse_all_right(ctx, files, 3, 'restarted after give-up')
