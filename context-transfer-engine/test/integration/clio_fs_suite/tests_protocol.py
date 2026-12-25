"""Builds on different protocol numbers must not work together. The other
build is played by this one with CLIO_TEST_PROTOCOL_VERSION set."""
import time

from suite import test
from tests_fault import OP_DEADLINE, _await_log, _log_size
from tests_replcache import _start_node

_OTHER = '9999'
_STOPPED = r'this node \(\d+\) does not start'


def _start_as_other(ctx, nodes):
  """Kill the daemons of `nodes` and start them again as the other build.
  @return {node: size of its log before}"""
  cl, sizes = ctx.cl, {}
  for i in nodes:
    cl.kill_fuse(ctx.hosts[i])
    cl.kill_runtime(ctx.hosts[i])
    sizes[i] = _log_size(ctx, ctx.hosts[i])
  cl.extra_env['CLIO_TEST_PROTOCOL_VERSION'] = _OTHER
  try:
    for i in nodes:
      cl.start_runtime(ctx.hosts[i])
  finally:
    cl.extra_env.pop('CLIO_TEST_PROTOCOL_VERSION')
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
  """One node comes back with another build while the others serve. It must
  stop before it opens its store, and the others must go on as with any node
  that is down. With the right build it comes back with everything."""
  n, other = len(ctx.hosts), 1
  for k in range(12):
    ctx.ok(k % n, 'write_file', path=ctx.p(f'f{k}'), size=65536, seed=k,
           fsync=True)
  sizes = _start_as_other(ctx, [other])
  h = ctx.hosts[other]
  ctx.check(_await_log(ctx, h, _STOPPED, sizes[other], 60),
            'the other build does not say why it stops')
  ctx.check(_gone(ctx, other), 'the other build goes on running')
  with open(ctx.cl.log_path(h, 'runtime'), errors='replace') as f:
    f.seek(sizes[other])
    said = f.read()
  ctx.check('recovered' not in said.lower(), 'it opened its store first')
  time.sleep(30)  # until the others stand in for it
  for i in (i for i in range(n) if i != other):
    for k in range(12):
      _same(ctx, i, ctx.p(f'f{k}'), k)
  _start_node(ctx, other)
  for i in range(n):
    for k in range(12):
      _same(ctx, i, ctx.p(f'f{k}'), k)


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
    ctx.check(_await_log(ctx, ctx.hosts[i], _STOPPED, sizes[i], 10),
              f'node{i} does not say why it stopped')


@test('client_of_other_build', 'fault', min_nodes=1, redeploy_after=True,
      timeout=600)
def t_client_of_other_build(ctx):
  """A mount from another build must refuse to start, at once and with the
  reason, and leave the runtime as it was."""
  cl, h = ctx.cl, ctx.hosts[0]
  ctx.ok(0, 'write_file', path=ctx.p('f'), size=65536, seed=1, fsync=True)
  pid = cl.runtime_pid(h)
  cl.kill_fuse(h)
  cl.agents.pop(h, None)
  log = cl.log_path(h, 'fuse')
  with open(log, 'rb') as f:
    size = len(f.read())
  cl.extra_env['CLIO_TEST_PROTOCOL_VERSION'] = _OTHER
  t0 = time.time()
  try:
    cl._launch_fuse(h)
  finally:
    cl.extra_env.pop('CLIO_TEST_PROTOCOL_VERSION')
  while cl.fuse_pid(h) and time.time() - t0 < 60:
    time.sleep(0.2)
  ctx.metrics['refused_after_s'] = round(time.time() - t0, 1)
  ctx.check(time.time() - t0 < 10, 'the daemon does not stop at once')
  with open(log, errors='replace') as f:
    f.seek(size)
    ctx.check('runs another build' in f.read(), 'it does not say why')
  ctx.check(cl.runtime_pid(h) == pid, 'the runtime did not survive')
  ctx.check(cl.mount(h) is True, 'the right build does not mount')
  _same(ctx, 0, ctx.p('f'), 1)
