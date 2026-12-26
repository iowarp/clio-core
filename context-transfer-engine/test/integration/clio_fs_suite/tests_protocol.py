"""Builds on different protocol numbers must not work together. The other
build is played by this one with CLIO_TEST_PROTOCOL_VERSION set, or it is a
real one: CLIO_SUITE_OTHER_BIN=<its bin directory>."""
import contextlib
import copy
import os
import socket
import threading
import time

from suite import TestUnsupported, test
from tests_fault import OP_DEADLINE, _await_log, _log_size
from tests_replcache import _start_node

_OTHER = '9999'
_STOPPED = r'this node \(\d+\) does not start'


@contextlib.contextmanager
def _other_build(cl):
  """Within the block, daemons and mounts are started from the other build."""
  own, other = cl.bin_dir, os.environ.get('CLIO_SUITE_OTHER_BIN')
  if other:
    cl.bin_dir = other
  else:
    cl.extra_env['CLIO_TEST_PROTOCOL_VERSION'] = _OTHER
  try:
    yield
  finally:
    cl.bin_dir = own
    cl.extra_env.pop('CLIO_TEST_PROTOCOL_VERSION', None)


def _start_as_other(ctx, nodes):
  """Kill the daemons of `nodes` and start them again as the other build.
  @return {node: size of its log before}"""
  cl, sizes = ctx.cl, {}
  for i in nodes:
    cl.kill_fuse(ctx.hosts[i])
    cl.kill_runtime(ctx.hosts[i])
    sizes[i] = _log_size(ctx, ctx.hosts[i])
  with _other_build(cl):
    for i in nodes:
      cl.start_runtime(ctx.hosts[i])
  return sizes


def _gone(ctx, i, timeout=30):
  """Whether node i's daemon exits within `timeout` seconds."""
  t0 = time.time()
  while time.time() - t0 < timeout:
    if not ctx.cl.runtime_pid(ctx.hosts[i]):
      return True
    time.sleep(0.5)
  return False


def _same(ctx, i, path, seed):
  """Fail unless node i reads what was written to the file. (verify_file gives
  its verdict in its reply; the call only fails when it can't read.)"""
  got = ctx.ok(i, 'verify_file', path=path, size=65536, seed=seed,
               timeout=OP_DEADLINE)
  ctx.check(got['ok'], f'node{i} reads wrong contents from {path}: {got}')


@test('other_build_joins', 'fault', min_nodes=3, redeploy_after=True,
      timeout=900, needs_replication=True)
def t_other_build_joins(ctx):
  """A node that is down comes back with another build while the others serve.
  It must stop before it opens its store, and the others must not have a single
  error from it. With the right build it comes back with everything."""
  n, other = len(ctx.hosts), 1
  for k in range(12):
    ctx.ok(k % n, 'write_file', path=ctx.p(f'f{k}'), size=65536, seed=k,
           fsync=True)
  h, rest = ctx.hosts[other], [i for i in range(n) if i != other]
  pids = {i: ctx.cl.runtime_pid(ctx.hosts[i]) for i in rest}
  ctx.cl.kill_fuse(h)
  ctx.cl.kill_runtime(h)
  _await_working(ctx, rest)  # the others stand in for it
  sizes = _start_as_other(ctx, [other])
  bad, rounds, t0 = [], 0, time.time()
  while time.time() - t0 < 45:
    for i in rest:
      bad += _errors(ctx, i, f'during{i}_{rounds}', rounds % 12)
    rounds += 1
  ctx.metrics['rounds_during_join'] = rounds
  ctx.check(not bad, f'errors while the other build tried to join: {bad[:5]}')
  ctx.check(_await_log(ctx, h, _STOPPED, sizes[other], 60),
            'the other build does not say why it stops')
  ctx.check(_gone(ctx, other), 'the other build goes on running')
  with open(ctx.cl.log_path(h, 'runtime'), errors='replace') as f:
    f.seek(sizes[other])
    said = f.read()
  ctx.check('recovered' not in said.lower(), 'it opened its store first')
  ctx.check(pids == {i: ctx.cl.runtime_pid(ctx.hosts[i]) for i in rest},
            'a runtime of the others was restarted')
  for i in rest:
    for k in range(12):
      _same(ctx, i, ctx.p(f'f{k}'), k)
  _start_node(ctx, other)
  for i in range(n):
    for k in range(12):
      _same(ctx, i, ctx.p(f'f{k}'), k)


def _errors_while_down(ctx, rest, tag, secs=40):
  """Work on `rest` for `secs`. @return what failed"""
  bad, k, t0 = [], 0, time.time()
  while time.time() - t0 < secs:
    for i in rest:
      bad += _errors(ctx, i, f'{tag}{i}_{k}', k % 12)
    k += 1
  return bad


@test('other_build_restarts_at_once', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_other_build_restarts_at_once(ctx):
  """A node is killed and starts with another build at once, before the others
  hold it for dead. They must have no more errors than when it just stays
  down, and go on with its stand-in."""
  cl, n, other = ctx.cl, len(ctx.hosts), 1
  h, rest = ctx.hosts[other], [i for i in range(n) if i != other]
  for k in range(12):
    ctx.ok(k % n, 'write_file', path=ctx.p(f'f{k}'), size=65536, seed=k,
           fsync=True)
  cl.kill_fuse(h)
  cl.kill_runtime(h)
  down = _errors_while_down(ctx, rest, 'down')
  _await_working(ctx, rest)
  _start_node(ctx, other)
  _await_working(ctx, range(n))
  sizes = _start_as_other(ctx, [other])
  wrong = _errors_while_down(ctx, rest, 'wrong')
  ctx.metrics['errors'] = f'{len(down)} just down, {len(wrong)} wrong build'
  ctx.check(_await_log(ctx, h, _STOPPED, sizes[other], 60),
            'the other build does not say why it stops')
  # Two more may come from the moment of the kill alone.
  ctx.check(len(wrong) <= len(down) + 2,
            f'more errors with the wrong build: {len(wrong)} instead of '
            f'{len(down)}, {wrong[:5]}')
  _await_working(ctx, rest)
  _start_node(ctx, other)
  _await_working(ctx, range(n))


@test('two_builds_start_together', 'fault', min_nodes=2, redeploy_after=True,
      timeout=900)
def t_two_builds_start_together(ctx):
  """Every node is down, and two builds start at once. No node may go on:
  neither build can know which one the volume belongs to."""
  cl, n = ctx.cl, len(ctx.hosts)
  ctx.ok(0, 'write_file', path=ctx.p('f'), size=4096, seed=1, fsync=True)
  for h in ctx.hosts:
    cl.kill_fuse(h)
    cl.kill_runtime(h)
  sizes = _start_as_other(ctx, [0])
  for i in range(1, n):
    sizes[i] = _log_size(ctx, ctx.hosts[i])
    cl.start_runtime(ctx.hosts[i])
  up = [i for i in range(n) if not _gone(ctx, i)]
  # Started one after the other, the first may have been serving already.
  ctx.metrics['still_up'] = str(up)
  ctx.check(0 not in up or len(up) == 1, f'two builds run together: {up}')
  for i in set(range(n)) - set(up):
    ctx.check(_await_log(ctx, ctx.hosts[i], _STOPPED, sizes[i], 60),
              f'node{i} does not say why it stopped')


def _start_together(ctx, good, wrong):
  """Start node `good`, and node `wrong` as the other build, at the same
  moment: a wrong build stops within about a second, so one after the other
  they don't meet."""
  other = copy.copy(ctx.cl)
  other.extra_env = dict(ctx.cl.extra_env)

  def start_wrong():
    with _other_build(other):
      other.start_runtime(ctx.hosts[wrong])

  t = threading.Thread(target=start_wrong)
  t.start()
  ctx.cl.start_runtime(ctx.hosts[good])
  t.join()


@test('good_node_restarts_beside_wrong', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_good_node_restarts_beside_wrong(ctx):
  """Node 0 serves. Nodes 1 and 2 start at the same time, 2 with another
  build. Only node 2 may stop; node 1 must come back and work."""
  cl, met = ctx.cl, 0
  for k in range(12):
    ctx.ok(k % 3, 'write_file', path=ctx.p(f'f{k}'), size=65536, seed=k,
           fsync=True)
  for _ in range(4):
    for i in (1, 2):
      cl.kill_fuse(ctx.hosts[i])
      cl.kill_runtime(ctx.hosts[i])
    size = _log_size(ctx, ctx.hosts[1])
    wrong = _log_size(ctx, ctx.hosts[2])
    _start_together(ctx, good=1, wrong=2)
    ctx.check(_await_log(ctx, ctx.hosts[2], _STOPPED, wrong, 90),
              'the wrong build does not stop')
    ctx.check(_gone(ctx, 2), 'the wrong build goes on running')
    ctx.check(cl.runtime_up(ctx.hosts[1]) is True, 'the good node stopped too')
    # Did it see the other one starting? Else the round showed nothing.
    met += _await_log(ctx, ctx.hosts[1], r'node \d+ runs another build', size,
                      20)
    ctx.check(cl.runtime_pid(ctx.hosts[1]), 'the good node stopped too')
    ctx.check(cl.mount(ctx.hosts[1]) is True, 'the good node does not mount')
    cl.agents.pop(ctx.hosts[1], None)
    _start_node(ctx, 2)
    _await_working(ctx, range(3))
  ctx.metrics['rounds_in_which_they_met'] = f'{met} of 4'
  ctx.check(met > 0, 'the two never started at the same time')
  for i in range(3):
    for k in range(12):
      _same(ctx, i, ctx.p(f'f{k}'), k)


def _remote_client_refused(ctx, h):
  """The same by the network address, as from another machine: that client
  can't look at the runtime's record, so the runtime has to tell it."""
  cl = ctx.cl
  addr = socket.gethostbyname(h)
  remote = {'CLIO_SERVER_ADDR': addr, 'CLIO_IPC_MODE': 'TCP'}
  before = {k: cl.extra_env.get(k) for k in remote}
  log, rt_size = cl.log_path(h, 'fuse'), _log_size(ctx, h)
  with open(log, 'rb') as f:
    size = len(f.read())
  t0 = time.time()
  try:
    cl.extra_env.update(remote)
    with _other_build(cl):
      cl._launch_fuse(h)
  finally:
    for k, v in before.items():
      if v is None:
        cl.extra_env.pop(k)
      else:
        cl.extra_env[k] = v
  while cl.fuse_pid(h) and time.time() - t0 < 60:
    time.sleep(0.2)
  ctx.metrics['remote_refused_after_s'] = round(time.time() - t0, 1)
  ctx.check(not cl.fuse_pid(h) and time.time() - t0 < 10,
            'the remote client does not stop at once')
  with open(log, errors='replace') as f:
    f.seek(size)
    ctx.check('The runtime runs another build' in f.read(),
              'the remote client does not say why')
  ctx.check(_await_log(ctx, h, r"from a client '[^']+' at [\d.:a-f]+ that runs "
                       'another build', rt_size, 60),
            'the runtime does not say who it refused')


@test('client_of_other_build', 'fault', min_nodes=1, redeploy_after=True,
      timeout=600)
def t_client_of_other_build(ctx):
  """A mount from another build must refuse to start, at once and with the
  reason, and leave the runtime as it was. One from before the number can't
  tell: the runtime does not answer it, says why, and it never mounts."""
  cl, h = ctx.cl, ctx.hosts[0]
  ctx.ok(0, 'write_file', path=ctx.p('f'), size=65536, seed=1, fsync=True)
  pid = cl.runtime_pid(h)
  cl.kill_fuse(h)
  cl.agents.pop(h, None)
  log = cl.log_path(h, 'fuse')
  with open(log, 'rb') as f:
    size = len(f.read())
  rt_size = _log_size(ctx, h)
  t0 = time.time()
  with _other_build(cl):
    cl._launch_fuse(h)
  while cl.fuse_pid(h) and time.time() - t0 < 60:
    time.sleep(0.2)
  if cl.fuse_pid(h) and os.environ.get('CLIO_SUITE_OTHER_BIN'):
    ctx.check(_await_log(ctx, h, r"from a client '[^']+' at [\d.:a-f]+ that "
                         'runs another build', rt_size, 1),
              'the runtime does not say why')
    with open(log, errors='replace') as f:
      f.seek(size)
      ctx.check('backend hash' not in f.read(), 'the old build mounted')
    cl.kill_fuse(h)
  else:
    ctx.metrics['refused_after_s'] = round(time.time() - t0, 1)
    ctx.check(time.time() - t0 < 10, 'the daemon does not stop at once')
    with open(log, errors='replace') as f:
      f.seek(size)
      ctx.check('runs another build' in f.read(), 'it does not say why')
    _remote_client_refused(ctx, h)
  ctx.check(cl.runtime_pid(h) == pid, 'the runtime did not survive')
  ctx.check(cl.mount(h) is True, 'the right build does not mount')
  _same(ctx, 0, ctx.p('f'), 1)


def _errors(ctx, i, name, k):
  """Create a file on node i and read f<k>. @return what went wrong"""
  bad = []
  got = _change(ctx, i, ctx.p(name))
  if got != 'ok':
    bad.append(f'node{i} create: {got}')
  r = ctx.call(i, 'verify_file', path=ctx.p(f'f{k}'), size=65536, seed=k,
               timeout=OP_DEADLINE)
  if not r.get('ok') or not r['ret']['ok']:
    bad.append(f'node{i} read f{k}: {r.get("err") or r.get("ret")}')
  return bad


def _await_working(ctx, nodes, timeout=150):
  """Wait until `nodes` create files and read f0..f11 without an error, as
  they must once a node that is down has a stand-in. @return seconds waited"""
  t0, tries = time.time(), 0
  while True:
    bad = []
    for i in nodes:
      for k in range(12):
        bad += _errors(ctx, i, f'on{i}_{tries}_{k}', k)
        if bad:
          break
    if not bad:
      return round(time.time() - t0, 1)
    ctx.check(time.time() - t0 < timeout, f'still failing: {bad}')
    tries += 1
    time.sleep(2)


def _goes_on_without(ctx, other, rest, sizes):
  """Stop the node with the other build: the rest must say so and work again
  by themselves, their runtimes and mounts untouched."""
  cl = ctx.cl
  pids = {i: cl.runtime_pid(ctx.hosts[i]) for i in rest}
  cl.kill_runtime(ctx.hosts[other])
  ctx.metrics['goes_on_after_s'] = _await_working(ctx, rest)
  ctx.check(pids == {i: cl.runtime_pid(ctx.hosts[i]) for i in rest},
            'a runtime of the others was restarted')
  for i in rest:
    ctx.check(_await_log(ctx, ctx.hosts[i],
                         r'no longer serves with another build', sizes[i], 60),
              f'node{i} does not say that it goes on')


def _refused(ctx, nodes):
  """Fail unless `nodes` refuse every operation with EPROTO, and at once."""
  got, t0 = {}, time.time()
  for i in nodes:
    got[f'{i} create'] = _change(ctx, i, ctx.p(f'new{i}'))
    for k in range(3):
      r = ctx.call(i, 'verify_file', path=ctx.p(f'f{k}'), size=65536, seed=k,
                   timeout=OP_DEADLINE)
      got[f'{i} read f{k}'] = ('ok' if r.get('ok')
                               else str(r.get('err')).split(':')[0])
  took = time.time() - t0
  ctx.metrics['refused'] = f'{len(got)} operations in {took:.1f} s'
  ctx.check(set(got.values()) == {'EPROTO'},
            f'while two builds serve the volume: {got}')
  ctx.check(took < 10, f'refusing takes {took:.1f} s')


def _open_file_refused(ctx, held):
  """A file that node 0 opened before the builds met: a change must not be
  reported as safe, and a read gives an error or what was written."""
  r = ctx.call(0, 'fpread_verify', h=held, off=0, length=4096, seed=50,
               timeout=OP_DEADLINE)
  ctx.metrics['open_read'] = str(r.get('ret') if r.get('ok') else r.get('err'))
  ctx.check(not r.get('ok') or r.get('ret') is None,
            f'an open file reads wrong bytes: {r.get("ret")}')
  w = ctx.call(0, 'fpwrite', h=held, off=65536, length=4096, seed=51,
               timeout=OP_DEADLINE)
  s = ctx.call(0, 'fsync', h=held, timeout=OP_DEADLINE)
  ctx.metrics['open_write'] = 'ok' if w.get('ok') else str(w.get('err'))
  ctx.metrics['open_fsync'] = 'ok' if s.get('ok') else str(s.get('err'))
  ctx.check(not (w.get('ok') and s.get('ok')),
            'a write to an open file was reported as safe')
  ctx.call(0, 'close', h=held, timeout=OP_DEADLINE)


def _change(ctx, i, path):
  """@return 'ok' or the error's name of creating a file on node i"""
  r = ctx.call(i, 'write_file', path=path, size=4096, seed=3, fsync=True,
               timeout=OP_DEADLINE)
  return 'ok' if r.get('ok') else str(r.get('err')).split(':')[0]


@test('two_builds_meet_while_serving', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_two_builds_meet_while_serving(ctx):
  """Cut off from the others, one node's runtime restarts with another build:
  nobody answers, so it serves. (It can't be mounted there: alone, it can't
  know the newest root directory.) Once the link is back, both sides must say
  so, and the others must refuse every operation, reads too.
  Once that node is stopped the others go on without a restart, and with the
  right build on it all is there."""
  cl, n = ctx.cl, len(ctx.hosts)
  other = n - 1  # node 1 of 3 owns "/": the other test takes that one
  rest = [i for i in range(n) if i != other]
  for k in range(12):
    ctx.ok(k % n, 'write_file', path=ctx.p(f'f{k}'), size=65536, seed=k,
           fsync=True)
  ctx.ok(0, 'write_file', path=ctx.p('open'), size=65536, seed=50, fsync=True)
  held = ctx.ok(0, 'open', path=ctx.p('open'), flags='rw')
  h = ctx.hosts[other]
  cl.partition(h, rest)
  for i in rest:
    cl.partition(ctx.hosts[i], [other])
  time.sleep(45)  # until each side holds the other for dead
  cl.kill_fuse(h)
  cl.kill_runtime(h)
  with _other_build(cl):
    cl.start_runtime(h)
  ctx.check(cl.runtime_up(h) is True, 'the cut-off node does not start')
  time.sleep(15)  # longer than it waits for the others' numbers
  ctx.check(cl.runtime_pid(h), 'the cut-off node does not go on')
  sizes = {i: _log_size(ctx, ctx.hosts[i]) for i in range(n)}
  for x in ctx.hosts:
    cl.heal(x)
  time.sleep(20)
  _refused(ctx, rest)
  _open_file_refused(ctx, held)
  for i in range(n):
    ctx.check(_await_log(ctx, ctx.hosts[i], r'runs another build', sizes[i],
                         60), f'node{i} does not report the other build')
  _goes_on_without(ctx, other, rest, sizes)
  _start_node(ctx, other)
  time.sleep(10)
  got = {i: _change(ctx, i, ctx.p(f'later{i}')) for i in range(n)}
  ctx.check(set(got.values()) == {'ok'}, f'changes with one build: {got}')
  for i in range(n):
    for k in range(12):
      _same(ctx, i, ctx.p(f'f{k}'), k)


@test('build_without_number_joins', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_build_without_number_joins(ctx):
  """One node comes back with a build from before the protocol number (needs
  CLIO_SUITE_OTHER_BIN). That build can't stop itself. The others must refuse
  every operation and say why, and nothing may be damaged. Once that node is
  stopped they go on without a restart, and with the right build on it
  everything is there."""
  if not os.environ.get('CLIO_SUITE_OTHER_BIN'):
    raise TestUnsupported('needs the other build: CLIO_SUITE_OTHER_BIN')
  cl, n, other = ctx.cl, len(ctx.hosts), 1
  rest = [i for i in range(n) if i != other]
  for k in range(12):
    ctx.ok(k % n, 'write_file', path=ctx.p(f'f{k}'), size=65536, seed=k,
           fsync=True)
  sizes = {i: _log_size(ctx, ctx.hosts[i]) for i in rest}
  _start_as_other(ctx, [other])
  for i in rest:
    ctx.check(_await_log(ctx, ctx.hosts[i], r'runs another build', sizes[i],
                         60), f'node{i} does not report the other build')
  time.sleep(20)
  _refused(ctx, rest)
  ctx.metrics['other_still_up'] = not _gone(ctx, other, 1)
  _goes_on_without(ctx, other, rest, sizes)
  _start_node(ctx, other)
  time.sleep(10)
  got = {i: _change(ctx, i, ctx.p(f'later{i}')) for i in range(n)}
  ctx.check(set(got.values()) == {'ok'}, f'changes with one build: {got}')
  for i in range(n):
    for k in range(12):
      _same(ctx, i, ctx.p(f'f{k}'), k)
