#!/usr/bin/env python3
"""clio-fs distributed POSIX / scale / fault-tolerance test suite.

Run inside a SLURM allocation (the node list comes from SLURM_JOB_NODELIST)
or with --hosts.  Deploys clio_run + the CTE filesystem chain + a
clio_cte_fuse mount on every node (cluster.py), starts a per-node POSIX agent
(agent.py) and runs the registered tests against the FUSE mounts.

  python3 suite.py --bin build_fs/bin --out ~/clio_fs_suite/run1 \
      --groups posix,dist,fault [--nodes 8] [--only name1,name2]

Every test result is one of:
  PASS   behaved exactly as POSIX (or the documented clio contract) requires
  FAIL   wrong answer: data corruption, wrong errno, stale/missing namespace
  HANG   an operation did not return inside its deadline (the FUSE
         connection is aborted and the node redeployed afterwards)
  ERROR  the harness itself could not run the test (deploy failure etc.)
  UNSUP  the feature is intentionally not implemented (e.g. flock), noted
         so the report states the limitation instead of hiding it
Results stream to <out>/results.jsonl; a summary lands in <out>/summary.md.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cluster import Cluster, parallel  # noqa: E402

TESTS = []


def test(name, group, min_nodes=1, max_nodes=None, timeout=900,
         redeploy_after=False, needs_replication=False):
  """Register a test function f(ctx).

  needs_replication: the test expects data or metadata to stay available
  while its node is down, which only a copy on another node (the
  replication chimod) gives; under --replication none it is reported UNSUP.
  """
  def deco(fn):
    TESTS.append({'name': name, 'group': group, 'fn': fn,
                  'min_nodes': min_nodes, 'max_nodes': max_nodes,
                  'timeout': timeout, 'redeploy_after': redeploy_after,
                  'needs_replication': needs_replication,
                  'doc': (fn.__doc__ or '').strip().split('\n')[0]})
    return fn
  return deco


class TestFailure(Exception):
  """A POSIX / consistency expectation was violated."""


class TestHang(Exception):
  """An operation exceeded its deadline."""


class TestUnsupported(Exception):
  """The feature is a known, documented limitation."""


class Ctx:
  """Per-test handle: node agents, paths and assertion helpers."""

  def __init__(self, cluster, name, hosts):
    self.cl = cluster
    self.name = name
    self.hosts = hosts
    self.notes = []
    self.metrics = {}
    self.dir = f'{cluster.mnt}/t_{name}'
    self.hang_hosts = set()

  def require_cap(self, cap):
    """Stop the test as UNSUP if the backend lacks a capability.

    Call it where a test reaches a check of that behavior, so the checks
    before it still run (and can fail) on every backend.
    @param cap a key of BACKEND_CAPS
    """
    why = missing_cap(self.cl.fs_backend, (cap,))
    if why is not None:
      raise TestUnsupported(why)

  def a(self, i):
    """Agent for the i-th node of this test."""
    return self.cl.agent(self.hosts[i % len(self.hosts)])

  def p(self, *parts):
    return '/'.join([self.dir] + [str(x) for x in parts])

  def call(self, i, op, timeout=120, **args):
    """Run op on node i; raise on hang, return reply. A verify_file that
    could read the file but found other bytes than were written counts as
    failed ('wrong' is set in the reply), so nobody has to remember to look at
    its verdict; verdict() gives it to those who tell the two apart."""
    r = self.verdict(i, op, timeout=timeout, **args)
    if op == 'verify_file' and r.get('ok') and not r['ret']['ok']:
      r = dict(r, ok=False, wrong=True, err=f'wrong contents: {r["ret"]}')
    return r

  def verdict(self, i, op='verify_file', timeout=120, **args):
    """Like call(), but the reply is as the agent gave it: for verify_file
    r['ok'] says that the file could be read, r['ret']['ok'] that it is
    right."""
    r = self.a(i).call(op, timeout=timeout, **args)
    if r.get('hang') or r.get('agent_dead'):
      self.hang_hosts.add(self.hosts[i % len(self.hosts)])
      raise TestHang(f'node{i} {self.hosts[i % len(self.hosts)]} '
                     f'{op}({_short(args)}) -> {r.get("err")}')
    return r

  def ok(self, i, op, timeout=120, **args):
    """Run op on node i and require success; return its value."""
    r = self.call(i, op, timeout=timeout, **args)
    if not r.get('ok'):
      raise TestFailure(f'node{i} {op}({_short(args)}) failed: {r.get("err")}')
    return r['ret']

  def err(self, i, op, expect, timeout=120, **args):
    """Require op on node i to fail with errno name(s) in expect."""
    import errno as E
    r = self.call(i, op, timeout=timeout, **args)
    names = expect if isinstance(expect, (list, tuple)) else [expect]
    codes = [getattr(E, n) for n in names]
    if r.get('ok'):
      raise TestFailure(f'node{i} {op}({_short(args)}) succeeded; '
                        f'expected {names}')
    if r.get('errno') not in codes:
      raise TestFailure(f'node{i} {op}({_short(args)}) -> {r.get("err")}; '
                        f'expected {names}')
    return r

  def check(self, cond, msg):
    if not cond:
      raise TestFailure(msg)

  def note(self, msg):
    self.notes.append(msg)

  def all_nodes(self, op, timeout=120, **args):
    """Run op on every node concurrently; return replies."""
    rs = parallel(lambda i: self.a(i).call(op, timeout=timeout, **args),
                  list(range(len(self.hosts))))
    for i, r in enumerate(rs):
      if isinstance(r, Exception):
        raise TestFailure(f'node{i} {op}: {r}')
      if r.get('hang') or r.get('agent_dead'):
        self.hang_hosts.add(self.hosts[i])
        raise TestHang(f'node{i} {op}({_short(args)}) -> {r.get("err")}')
    return rs

  def each(self, fn):
    """Run fn(i) for every node concurrently; re-raise the first error."""
    rs = parallel(fn, list(range(len(self.hosts))))
    for r in rs:
      if isinstance(r, Exception):
        raise r
    return rs

  def eventually(self, fn, timeout=10.0, period=0.25):
    """Poll fn() (returns (done, info)) until true or timeout; return info.

    Used for cross-node visibility where the adapter's attribute-cache TTL
    allows bounded staleness.  The elapsed time is the staleness observed.
    """
    t0 = time.time()
    done, info = fn()
    while not done and time.time() - t0 < timeout:
      time.sleep(period)
      done, info = fn()
    return done, info, time.time() - t0


def _short(args):
  s = json.dumps(args)
  return s if len(s) < 200 else s[:200] + '...'


def load_tests():
  import tests_posix  # noqa: F401
  import tests_dist  # noqa: F401
  import tests_cut  # noqa: F401
  import tests_drop  # noqa: F401
  import tests_fault  # noqa: F401
  import tests_links  # noqa: F401
  import tests_protocol  # noqa: F401
  import tests_apps  # noqa: F401
  import tests_perf  # noqa: F401
  import tests_bdev  # noqa: F401
  import tests_dirs  # noqa: F401
  import tests_capacity  # noqa: F401
  import tests_stress  # noqa: F401
  import tests_safe  # noqa: F401
  import tests_mdtest  # noqa: F401
  import tests_copy  # noqa: F401
  import tests_tier  # noqa: F401
  import tests_zeros  # noqa: F401
  import tests_copies  # noqa: F401
  import tests_replcache  # noqa: F401
  import tests_replace  # noqa: F401
  import tests_cache  # noqa: F401
  import tests_coherence  # noqa: F401
  import tests_ids  # noqa: F401
  import tests_newdisk  # noqa: F401


def pbs_hosts():
  """Hosts of the enclosing PBS job, in nodefile order, each once.

  @return the host names, or [] outside a PBS job
  """
  nf = os.environ.get('PBS_NODEFILE')
  if not nf or not os.path.exists(nf):
    return []
  with open(nf) as f:
    return list(dict.fromkeys(ln.strip() for ln in f if ln.strip()))


def slurm_hosts():
  """Hosts of the enclosing allocation: SLURM, else PBS, else this node."""
  nl = os.environ.get('SLURM_JOB_NODELIST')
  if not nl:
    return pbs_hosts() or [os.uname().nodename.split('.')[0]]
  out = subprocess.run(['scontrol', 'show', 'hostnames', nl],
                       capture_output=True, text=True, check=True).stdout
  return out.split()


def snapshot_bins(src, dst):
  """Copy the daemon, the FUSE adapter and every shared library into the run
  directory, so a rebuild during a long run cannot swap binaries under it
  (a redeploy would otherwise mix old and new builds in one result set).
  RUNPATH is $ORIGIN, so the copies resolve each other.
  @return the directory to run the binaries from
  """
  import shutil
  os.makedirs(dst, exist_ok=True)
  wanted = [n for n in os.listdir(src)
            if n in ('clio_run', 'clio_cte_fuse', 'cte_search', 'cte_blob_op',
                     'clio_safe_bdev_dist_stress', 'clio_safe_bdev_recover',
                     'hfs_open_trunc') or
            (n.startswith('lib') and '.so' in n)]
  # A wanted symlink drags in its target: clio_run is a link to clio-run
  # since the CLI rename, and a snapshot with only the link cannot start a
  # runtime (sh: clio_run: not found).
  i = 0
  while i < len(wanted):
    sp = os.path.join(src, wanted[i])
    if os.path.islink(sp):
      target = os.readlink(sp)
      if '/' not in target and target not in wanted and \
          os.path.exists(os.path.join(src, target)):
        wanted.append(target)
    i += 1
  for name in wanted:
    sp = os.path.join(src, name)
    dp = os.path.join(dst, name)
    if os.path.islink(sp):
      if os.path.lexists(dp):
        os.unlink(dp)
      os.symlink(os.readlink(sp), dp)
    else:
      shutil.copy2(sp, dp)
      _rpath_to_origin(dp, src)
  return dst


def _rpath_to_origin(path, build_bin):
  """Point a snapshot copy's rpath entry for the build's bin dir at $ORIGIN.

  Build-tree binaries carry an ABSOLUTE DT_RPATH to the build dir, which wins
  over LD_LIBRARY_PATH; without this the "snapshot" still loads every library
  from the live build, so a rebuild during a run replaces code under the
  daemons (a delayed SIGBUS on NFS). Other entries (dependencies) are kept.
  @param path the copied ELF file
  @param build_bin the bin dir it was copied from
  """
  import subprocess
  try:
    cur = subprocess.run(['patchelf', '--print-rpath', path], check=True,
                         capture_output=True, text=True).stdout.strip()
  except (OSError, subprocess.CalledProcessError):
    print(f'warning: cannot read the rpath of {path} (patchelf missing?); '
          f'the snapshot may load libraries from {build_bin}')
    return
  real = os.path.realpath(build_bin)
  entries = [e for e in cur.split(':') if e]
  new = ['$ORIGIN' if os.path.realpath(e) == real else e for e in entries]
  if new != entries:
    subprocess.run(['patchelf', '--force-rpath', '--set-rpath', ':'.join(new),
                    path], check=True)


def cluster_mnt(cl):
  return cl.mnt


def redeploy(cl, log):
  log('redeploying cluster')
  cl.close_agents()
  parallel(cl.force_unmount, cl.hosts)
  cl.down(graceful=False)
  ok, msg = cl.up(wipe=True)
  log(f'redeploy: {msg}')
  return ok


def run_one(cl, t, hosts, log):
  """Execute one test; return a result record."""
  ctx = Ctx(cl, t['name'], hosts)
  rec = {'name': t['name'], 'group': t['group'], 'nodes': len(hosts),
         'doc': t['doc']}
  t0 = time.time()
  unsup = None
  if (cl.fs_backend in ('single_fs', 'shm_single') and
      t['name'] in SINGLE_FS_UNSUP):
    unsup = SINGLE_FS_UNSUP[t['name']]
  elif t['group'] == 'safe' and cl.profile != 'safe':
    # Without the array nothing dies when a test kills a disk, and the test
    # passes without having tested anything.
    unsup = 'needs the safe_bdev array of --profile safe'
  elif t.get('needs_replication') and cl.replication == 'none':
    unsup = ('needs a copy on another node; --replication none keeps one '
             'copy, so a down node\'s data and metadata are unavailable')
  if unsup is not None:
    rec['status'] = 'UNSUP'
    rec['error'] = unsup
    rec['secs'] = 0.0
    rec['notes'] = []
    rec['metrics'] = {}
    return rec
  try:
    # Every node's mount must be live: a test op on a dead mount would write
    # into the raw directory underneath and pass against local disk.
    for i in range(len(hosts)):
      if not ctx.ok(i, 'is_mounted', mnt=cluster_mnt(cl), timeout=30):
        raise TestFailure(f'node{i} {hosts[i]}: clio-fs is not mounted')
    ctx.ok(0, 'makedirs', path=ctx.dir, timeout=60)
    t['fn'](ctx)
    rec['status'] = 'PASS'
  except TestFailure as e:
    rec['status'] = 'FAIL'
    rec['error'] = str(e)
  except TestHang as e:
    rec['status'] = 'HANG'
    rec['error'] = str(e)
  except TestUnsupported as e:
    rec['status'] = 'UNSUP'
    rec['error'] = str(e)
  except Exception as e:  # pylint: disable=broad-except
    rec['status'] = 'ERROR'
    rec['error'] = f'{type(e).__name__}: {e}\n{traceback.format_exc()[-2000:]}'
  rec['secs'] = round(time.time() - t0, 2)
  # A partition a test set and did not undo (it raised first) survives the
  # test and even a redeploy, and every test after it then fails EIO
  # against a cluster that is silently split (reliability2: 30 failures).
  parallel(cl.heal, cl.hosts)
  if rec['status'] != 'HANG':
    # Free the test's data whatever the outcome: a failed test that filled
    # the tiers would otherwise make every later test in the leg fail ENOSPC
    # (seen: one oversized write took the 4 tests after it down). Diagnosis
    # lives in the notes and daemon logs, not in the leftover files. After a
    # HANG the node is redeployed anyway. Also exercises unlink/rmdir of
    # whole trees at scale.
    r = cl.agent(hosts[0]).call('rmtree', timeout=900, path=ctx.dir)
    if not r.get('ok'):
      ctx.notes.append(f'cleanup rmtree failed: {r.get("err")}')
  rec['notes'] = ctx.notes
  rec['metrics'] = ctx.metrics
  if ctx.hang_hosts:
    rec['hang_hosts'] = sorted(ctx.hang_hosts)
  return rec


def count_stalls(cl, hosts):
  """Scheduler 'worker N STALLED' warnings so far in each daemon's log (a
  runtime worker stuck in one task >1 s); attributed per test in the notes."""
  out = {}
  for h in hosts:
    try:
      with open(cl.log_path(h, 'runtime'), 'rb') as f:
        out[h] = f.read().count(b'STALLED on one task')
    except OSError:
      out[h] = 0
  return out


DAMAGED_LOG = b'could not be read completely'


def count_damaged(cl, hosts):
  """How often each daemon's log says that a restart could not read all of
  its metadata. A kill or a power loss never causes that (#1745)."""
  out = {}
  for h in hosts:
    try:
      with open(cl.log_path(h, 'runtime'), 'rb') as f:
        out[h] = f.read().count(DAMAGED_LOG)
    except OSError:
      out[h] = 0
  return out


def finished_tests(path):
  """Names of the tests a results.jsonl already holds a verdict for.

  @param path a leg's results.jsonl (may not exist)
  @return the set of test names whose last record is not NOTRUN
  """
  last = {}
  try:
    with open(path) as f:
      for line in f:
        try:
          rec = json.loads(line)
        except ValueError:
          continue
        last[rec.get('name')] = rec.get('status')
  except OSError:
    pass
  return {n for n, st in last.items() if st != 'NOTRUN'}


# Behaviors only some --fs-backend values implement: capability -> (the
# backends that have it, why a test of it is UNSUP elsewhere). A test calls
# ctx.require_cap(...) where it reaches a check of one.
BACKEND_CAPS = {
    'per_handle_peer_loss': (
        ('hash', 'shm_hash'),
        'fsync tells every handle open at a peer loss (#1562); only hash_fs '
        'implements it, so on this backend a second handle\'s fsync '
        'succeeds after a dead node took unsynced writes (#1643)'),
}


def missing_cap(backend, needs):
  """Return the reason a backend cannot run a test, or None.

  @param backend the --fs-backend value
  @param needs the capabilities the test checks (keys of BACKEND_CAPS)
  @return the UNSUP reason for the first missing capability, else None
  """
  for cap in needs:
    backends, why = BACKEND_CAPS[cap]
    if backend not in backends:
      return why
  return None


# Tests that cannot pass on the single_fs backend, with the reason (one line).
# Only consulted when --fs-backend single_fs is given; the default backend
# runs every test as before.
SINGLE_FS_UNSUP = {}


def wrong_names(groups, only, skip):
  """@return what is wrong with the names given to --groups, --only and --skip
  ('' if nothing): a run that skips what it does not know looks like a pass"""
  group_of = {t['name']: t['group'] for t in TESTS}
  known = set(group_of.values())
  wrong = []
  if groups - known:
    wrong.append(f'no such group: {" ".join(sorted(groups - known))} '
                 f'(there are: {" ".join(sorted(known))})')
  lost = (only | skip) - set(group_of)
  if lost:
    wrong.append(f'no such test: {" ".join(sorted(lost))}')
  apart = sorted(f'{n} ({group_of[n]})' for n in only - lost
                 if group_of[n] not in groups)
  if apart and not groups - known:
    wrong.append(f'not in the groups given: {" ".join(apart)}')
  return '; '.join(wrong)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--bin', required=True)
  ap.add_argument('--runtime', default='separate',
                  choices=['separate', 'embedded'],
                  help="'separate' (default): a clio_run daemon per node and "
                       "the FUSE daemon as its client. 'embedded': the FUSE "
                       "daemon runs the runtime in-process "
                       "(CLIO_WITH_RUNTIME=1); always starts fresh.")
  ap.add_argument('--replication', default='remote',
                  choices=['remote', 'none', 'local'],
                  help="'remote' (default): replication chimod with a local "
                       "replica and one remote copy (node-loss tests need "
                       "it); 'local': only a replica on the node itself; "
                       "'none': one copy of every byte, as DAOS "
                       "oclass SX rd_fac:0, for benchmark comparisons")
  ap.add_argument('--fs-backend', default='hash',
                  choices=['single_fs', 'shm_single', 'hash',
                           'shm_hash'],
                  help='namespace behind the mount: the filesystem module '
                       '(default), hash (the hash_fs module, low-level API, '
                       'kernel caching under leases) or single_fs (one '
                       'node: the namespace in the FUSE daemon, low-level '
                       'API, kernel caching; tests in SINGLE_FS_UNSUP are '
                       'reported UNSUP); shm_single is single_fs with its '
                       'file data path through the shm write-through '
                       'cache (shm_singlefs)')
  ap.add_argument('--out', required=True)
  ap.add_argument('--hosts', default='')
  ap.add_argument('--nodes', type=int, default=0,
                  help='use only the first N hosts')
  ap.add_argument('--groups', default='posix,dist,dirs,apps,perf,fault')
  ap.add_argument('--only', default='')
  ap.add_argument('--skip', default='')
  ap.add_argument('--cache', default='write_back',
                  choices=['write_thru', 'write_back'],
                  help='policy cache over the volatile and persistent cores '
                       '(layouts with a persistent tier); default as in '
                       'clio_default.yaml')
  ap.add_argument('--profile', default='persistent',
                  choices=['persistent', 'persistent_norepl', 'ram',
                           'tiered', 'safe', 'ares_tiers'],
                  help='persistent_norepl: disk tier + WALs but no '
                       'replication chimod and no periodic data flush, so '
                       'only fsync itself moves data off the RAM tier')
  ap.add_argument('--disk-gb', type=int, default=20,
                  help='size of each node\'s disk tier (GB)')
  ap.add_argument('--ram-gb', type=int, default=8,
                  help='persistent profiles: RAM tier per node (GB); 0 '
                       'drops the RAM tier (disk tier only)')
  ap.add_argument('--ram-mb', type=int, default=512,
                  help='tiered profile: RAM tier per node (MB)')
  ap.add_argument('--fast-mb', type=int, default=2048,
                  help='tiered profile: fast file tier per node (MB)')
  ap.add_argument('--ssd-mb', type=int, default=4096,
                  help='ares_tiers profile: SATA SSD tier per node (MB)')
  ap.add_argument('--probe-silence-s', type=int, default=0,
                  help='seconds of silence before a peer is declared dead '
                       '(0: CLIO_SUITE_PROBE_SILENCE_S or 10). Load-only '
                       'legs use the runtime default 30: a CPU-saturated '
                       'node can send nothing for >10 s and was falsely '
                       'declared dead, failing fsyncs EIO')
  ap.add_argument('--working-set-mb', type=int, default=0,
                  help='MB each node writes in the tier overflow / spill / '
                       'hot-set tests (0: 1.5x the RAM + fast tiers). The '
                       'CI tier-mix legs size the tiers as fractions of it')
  ap.add_argument('--organizer', default='frecency',
                  choices=['none', 'frecency', 'cyclic', 'scatter', 'hotset'],
                  help='tiered profile: CTE data organizer (tier migration)')
  ap.add_argument('--fsync-mode', default=None,
                  choices=['durable', 'deferred'],
                  help='CTE performance.fsync_mode (default: CTE default)')
  ap.add_argument('--attr-cache', default=None,
                  help='CLIO_FUSE_ATTR_CACHE_S for the mounts')
  ap.add_argument('--neighborhood', type=int, default=1,
                  help='CTE targets.neighborhood: how many nodes\' devices '
                       'each node may place blobs on')
  ap.add_argument('--local-root', default=None,
                  help='node-local state directory (default '
                       '/mnt/nvme/$USER/clio_fs_suite)')
  ap.add_argument('--port', type=int, default=9519)
  ap.add_argument('--net-suffix', default='-40g',
                  help='appended to each host name in the runtime hostfile '
                       '(the data network\'s name for the node). Default '
                       '-40g (Ares); pass an empty string where the host '
                       'name itself is the address to use')
  ap.add_argument('--budget-s', type=int, default=0,
                  help='stop starting tests this many seconds after the leg '
                       'began (0: no limit). Tests not started are recorded '
                       'NOTRUN, so a job with a walltime limit still tears '
                       'down and reports; continue with --resume')
  ap.add_argument('--resume', action='store_true',
                  help='skip tests that already have a result other than '
                       'NOTRUN in <out>/results.jsonl')
  ap.add_argument('--list', action='store_true')
  args = ap.parse_args()

  load_tests()
  if args.list:
    for t in TESTS:
      print(f'{t["group"]:6} {t["name"]:40} n>={t["min_nodes"]}  {t["doc"]}')
    return 0

  hosts = args.hosts.split(',') if args.hosts else slurm_hosts()
  if args.nodes:
    hosts = hosts[:args.nodes]
  os.makedirs(args.out, exist_ok=True)
  logf = open(os.path.join(args.out, 'suite.log'), 'a')

  def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    logf.write(line + '\n')
    logf.flush()

  groups = set(filter(None, args.groups.split(',')))
  only = set(filter(None, args.only.split(',')))
  skip = set(filter(None, args.skip.split(',')))
  wrong = wrong_names(groups, only, skip)
  if wrong:
    log(f'NOTHING RUN: {wrong}')
    return 2
  sel = [t for t in TESTS if t['group'] in groups and
         (not only or t['name'] in only) and t['name'] not in skip]
  big = [t['name'] for t in sel if len(hosts) < t['min_nodes']]
  if big:
    log(f'LEFT OUT, {len(hosts)} node(s) are too few: {" ".join(big)}')
  sel = [t for t in sel if len(hosts) >= t['min_nodes']]
  if not sel or only & set(big):
    log('NOTHING RUN: a test asked for by name was left out' if sel else
        'NOTHING RUN: no test is left')
    return 2
  # Fault tests last: they deliberately break the deployment.
  order = {'posix': 0, 'dist': 1, 'dirs': 2, 'apps': 3, 'perf': 4,
           'stress': 5, 'tier': 5, 'cache': 5, 'safe': 7, 'fault': 6,
           'repl': 6}
  sel.sort(key=lambda t: order.get(t['group'], 9))
  if args.resume:
    done = finished_tests(os.path.join(args.out, 'results.jsonl'))
    sel = [t for t in sel if t['name'] not in done]
  t_leg = time.time()
  cfg = run_config(args)
  log(f'START {len(hosts)} node(s) {cfg}')

  bin_dir = snapshot_bins(os.path.abspath(args.bin),
                          os.path.join(os.path.abspath(args.out), 'bin'))
  cl = Cluster(hosts, bin_dir, os.path.abspath(args.out),
               profile=args.profile, port=args.port,
               attr_cache_s=args.attr_cache, fsync_mode=args.fsync_mode,
               disk_gb=args.disk_gb, ram_gb=args.ram_gb, ram_mb=args.ram_mb,
               fast_mb=args.fast_mb, organizer=args.organizer,
               neighborhood=args.neighborhood, local_root=args.local_root,
               ssd_mb=args.ssd_mb, cache=args.cache,
               net_suffix=args.net_suffix, fs_backend=args.fs_backend,
               replication=args.replication, runtime=args.runtime)
  cl.working_set_mb = args.working_set_mb
  cl.probe_silence_s = args.probe_silence_s
  log(f'hosts={hosts} profile={args.profile} '
      f'neighborhood={args.neighborhood} tests={len(sel)}')
  ok, msg = cl.up(wipe=True)
  log(f'deploy: {msg}')
  resf = open(os.path.join(args.out, 'results.jsonl'), 'a')
  results = []
  if not ok:
    rec = {'name': 'deploy', 'group': 'setup', 'status': 'ERROR',
           'error': msg, 'nodes': len(hosts)}
    resf.write(json.dumps(rec) + '\n')
    results.append(rec)
  else:
    for k, t in enumerate(sel):
      if args.budget_s and time.time() - t_leg > args.budget_s:
        log(f'time budget ({args.budget_s} s) used up: '
            f'{len(sel) - k} test(s) not run')
        for u in sel[k:]:
          rec = {'name': u['name'], 'group': u['group'], 'status': 'NOTRUN',
                 'nodes': len(hosts), 'notes': [], 'metrics': {},
                 'error': 'not started: the leg\'s time budget ran out'}
          resf.write(json.dumps(rec) + '\n')
          results.append(rec)
        resf.flush()
        break
      nh = hosts if t['max_nodes'] is None else hosts[:t['max_nodes']]
      log(f'RUN  {t["group"]}/{t["name"]} on {len(nh)} node(s)')
      stalls0 = count_stalls(cl, hosts)
      damaged0 = count_damaged(cl, hosts)
      rec = run_one(cl, t, nh, log)
      stalls1 = count_stalls(cl, hosts)
      grew = {h: stalls1[h] - stalls0.get(h, 0) for h in stalls1
              if stalls1[h] > stalls0.get(h, 0)}
      if grew:
        rec.setdefault('notes', []).append(f'worker stall warnings: {grew}')
      worse = [h for h, k in count_damaged(cl, hosts).items()
               if k > damaged0.get(h, 0)]
      if worse:
        # No test damages a log on purpose, so a restart took what a crash
        # leaves for damage.
        rec['error'] = (f'{worse} noted damaged metadata after a restart; '
                        + rec.get('error', ''))
        if rec['status'] in ('PASS', 'UNSUP'):
          rec['status'] = 'FAIL'
      rec['config'] = cfg
      log(f'{rec["status"]:5} {t["name"]} ({rec["secs"]}s) [{cfg}] '
          f'{rec.get("error", "")[:400]}')
      for n in rec['notes']:
        log(f'      note: {n}')
      resf.write(json.dumps(rec) + '\n')
      resf.flush()
      results.append(rec)
      bad = cl.health() if rec['status'] != 'PASS' or \
          t['redeploy_after'] else {}
      if rec['status'] == 'HANG' or bad or t['redeploy_after']:
        if bad:
          log(f'health: {bad}')
        if not redeploy(cl, log):
          log('redeploy failed; aborting remaining tests')
          break
  cl.down(graceful=True)
  write_summary(args.out, results, hosts, args)
  counts = {}
  for r in results:
    counts[r['status']] = counts.get(r['status'], 0) + 1
  log(f'DONE {counts}')
  return 0 if all(r['status'] in ('PASS', 'UNSUP') for r in results) else 1


def run_config(args):
  """Describe what a run exercises, for every result line and the summary.

  A run's backend and peer transport are not visible in its results
  otherwise, and a default-backend run was once read as hash_fs evidence.
  @param args the parsed command line
  @return e.g. 'backend=hash transport=zmq shm_cache=on'
  """
  transport = (os.environ.get('CLIO_SUITE_PASS_CLIO_PEER_TRANSPORT') or
               os.environ.get('CLIO_PEER_TRANSPORT') or 'zmq')
  shm = 'off' if os.environ.get('CLIO_FS_SUITE_SHM_CACHE', '1') == '0' \
      else 'on'
  return (f'backend={args.fs_backend} transport={transport} '
          f'shm_cache={shm} replication={args.replication}')


def write_summary(out, results, hosts, args):
  counts = {}
  for r in results:
    counts[r['status']] = counts.get(r['status'], 0) + 1
  with open(os.path.join(out, 'summary.md'), 'w') as f:
    f.write(f'# clio-fs suite: {len(hosts)} node(s), profile '
            f'{args.profile}, attr_cache={args.attr_cache}, '
            f'{run_config(args)}\n\n')
    f.write(' '.join(f'**{k}** {v}' for k, v in sorted(counts.items())))
    f.write('\n\n| status | group | test | nodes | secs | detail |\n'
            '|---|---|---|---|---|---|\n')
    for r in results:
      det = (r.get('error') or '; '.join(r.get('notes', [])))
      det = det.replace('|', '/').replace('\n', ' ')[:300]
      f.write(f'| {r["status"]} | {r["group"]} | {r["name"]} | '
              f'{r["nodes"]} | {r.get("secs", "")} | {det} |\n')
    f.write('\n## Metrics\n\n')
    for r in results:
      if r.get('metrics'):
        f.write(f'- {r["name"]}: {json.dumps(r["metrics"])}\n')


if __name__ == '__main__':
  # Re-import as `suite` so the test modules (which `from suite import test`)
  # register into, and raise exceptions from, the same module object.
  import suite as _suite
  sys.exit(_suite.main())
