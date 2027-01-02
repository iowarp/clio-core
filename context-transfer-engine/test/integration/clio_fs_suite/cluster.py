#!/usr/bin/env python3
"""Deploy / tear down / fault-inject a clio-fs cluster over ssh.

One clio_run daemon per node, the filesystem + CTE chain composed from the
server config on every node (so `clio_run start` and `clio_run start --fresh`
bring the whole stack back with no separate compose step), and one
clio_cte_fuse mount per node at the same node-local path.

All state a node writes (storage tiers, metadata WAL, indexer log, memfd
links, logs of the daemons) lives under a node-local directory, never on
the shared NFS home: a shared WAL / memfd dir lets daemons on different
nodes clobber each other.
"""

import json
import os
import re
import shlex
import subprocess
import threading
import time

SSH = ['env', '-u', 'LD_LIBRARY_PATH', 'ssh', '-o', 'BatchMode=yes',
       '-o', 'StrictHostKeyChecking=no', '-o', 'LogLevel=ERROR',
       '-o', 'ConnectTimeout=10']


def sh(host, cmd, timeout=120, check=False):
  """Run cmd on host via ssh (locally when host is None)."""
  argv = SSH + [host, cmd] if host else ['bash', '-c', cmd]
  try:
    p = subprocess.run(argv, capture_output=True, timeout=timeout,
                       stdin=subprocess.DEVNULL)
    out = p.stdout.decode(errors='replace') + p.stderr.decode(errors='replace')
    rc = p.returncode
  except subprocess.TimeoutExpired:
    out, rc = f'ssh timeout after {timeout}s: {cmd}', 124
  if check and rc != 0:
    raise RuntimeError(f'[{host}] rc={rc}: {cmd}\n{out[-3000:]}')
  return rc, out


def parallel(fn, items):
  """Run fn(item) for every item concurrently; return results in order."""
  res = [None] * len(items)

  def run(i, it):
    try:
      res[i] = fn(it)
    except Exception as e:  # pylint: disable=broad-except
      res[i] = e
  ths = [threading.Thread(target=run, args=(i, it))
         for i, it in enumerate(items)]
  for t in ths:
    t.start()
  for t in ths:
    t.join()
  return res


class AgentConn:
  """A JSON-lines connection to agent.py running on one node."""

  def __init__(self, host, agent_py, env_prefix='',
               python='/usr/bin/python3'):
    self.host = host
    cmd = f'{env_prefix} exec {python} -u {agent_py}'
    self.p = subprocess.Popen(SSH + [host, cmd], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL)
    self.next_id = 1
    self.lock = threading.Lock()
    hello = self._readline(60)
    if hello is None:
      raise RuntimeError(f'agent on {host} did not start')
    self.pid = hello['ret']['pid']
    self.dead = False

  def _readline(self, timeout):
    box = {}

    def rd():
      box['l'] = self.p.stdout.readline()
    t = threading.Thread(target=rd, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive() or not box.get('l'):
      return None
    return json.loads(box['l'])

  def call(self, op, timeout=120, **args):
    """Invoke op on the node; returns the reply dict (never raises)."""
    with self.lock:
      if self.dead:
        return {'ok': False, 'err': 'agent dead', 'agent_dead': True}
      rid = self.next_id
      self.next_id += 1
      try:
        self.p.stdin.write((json.dumps({'id': rid, 'op': op, 'args': args,
                                        'timeout': timeout}) + '\n').encode())
        self.p.stdin.flush()
      except (BrokenPipeError, OSError):
        self.dead = True
        return {'ok': False, 'err': 'agent pipe broken', 'agent_dead': True}
      # The agent itself enforces `timeout`; allow slack for the reply.
      r = self._readline(timeout + 30)
      if r is None:
        self.dead = True
        return {'ok': False, 'err': 'agent unresponsive', 'agent_dead': True,
                'hang': True}
      return r

  def close(self):
    try:
      self.p.stdin.write(b'{"id":-1,"op":"exit"}\n')
      self.p.stdin.flush()
    except OSError:
      pass
    try:
      self.p.wait(5)
    except subprocess.TimeoutExpired:
      self.p.kill()


# Profile 'safe': each node's slow tier is a safe_bdev array of SAFE_MEMBERS
# file bdevs, the last SAFE_PARITY of them parity (max_failures).
SAFE_MEMBERS = 6
SAFE_PARITY = 2
SAFE_POOL_ID = '7100.0'
SAFE_MEMBER_POOL_MAJOR = 7101  # members are 7101.0 .. 7106.0


# Copies the replication pool keeps of each blob and inode record on the nodes
# after its owner. Two node losses at once need 2.
REMOTE_COPIES = int(os.environ.get('CLIO_SUITE_REMOTE_COPIES', '1'))
# Size of the metadata log above which the core writes a snapshot.
WAL_CAPACITY = os.environ.get('CLIO_SUITE_WAL_CAPACITY', '256MB')


class Cluster:
  """Owns the daemons, mounts and agents of an N-node clio-fs deployment."""

  def __init__(self, hosts, bin_dir, run_dir, profile='persistent',
               port=9519, attr_cache_s=None, num_threads=8,
               ram_gb=8, disk_gb=20, local_root=None, net_suffix='-40g',
               extra_env=None, replicate_period_ms=0, fsync_mode=None,
               ram_mb=512, fast_mb=2048, organizer='frecency',
               organizer_period_ms=2000, neighborhood=1, ssd_mb=4096,
               ssd_root=None, hdd_root=None, cache='write_back',
               fs_backend='hash', replication='remote',
               runtime='separate'):
    self.hosts = list(hosts)
    # 'separate' (default): a clio_run daemon per node, the FUSE daemon its
    # client over SHM. 'embedded': no clio_run; the FUSE daemon starts the
    # runtime in-process (CLIO_WITH_RUNTIME=1), composing the pools from the
    # same server config. Other clients on the node (agents, cte_search)
    # attach to it as before. An embedded runtime always starts fresh, so
    # restart/recovery tests do not apply to it.
    self.runtime = runtime
    # 'remote' (default): the replication chimod sits over the core chain
    # (a local persistent replica plus one copy on the next node), so data
    # survives a node loss. 'none': no replication chimod at all, one copy
    # of every byte -- the configuration DAOS runs as oclass SX, rd_fac:0,
    # used for like-for-like benchmark comparisons. Node-loss tests (the
    # fault group) need 'remote'.
    self.replication = replication
    # The filesystem chimod composed: 'hash' (hash_fs, the default),
    # 'shm_hash' (shm_hashfs), 'single_fs' (one node; no stream pool, no
    # replication) or 'shm_single' (shm_singlefs). The mount reaches it
    # through GenericFs (CLIO_FS_POOL).
    self.fs_backend = fs_backend
    # single_fs: the pool the daemon's namespace stores into (the chain
    # top; set by write_config).
    self.single_fs_core_pool = '512.0'
    # Policy cache over the volatile and persistent cores: 'write_back'
    # (default, as in clio_default.yaml) or 'write_thru'.
    self.cache = cache
    self.bin_dir = bin_dir
    self.run_dir = run_dir            # shared (NFS): configs, logs, results
    self.profile = profile
    self.port = port
    self.attr_cache_s = attr_cache_s
    self.num_threads = num_threads
    self.ram_gb = ram_gb
    self.disk_gb = disk_gb
    self.net_suffix = net_suffix
    user = os.environ.get('USER', 'user')
    self.local_root = local_root or f'/mnt/nvme/{user}/clio_fs_suite'
    self.mnt = f'{self.local_root}/mnt'
    self.extra_env = extra_env or {}
    # 0 = synchronous write-through to the persistent replica (a put acks
    # only once its durable copy exists); >0 = async sweep every N ms.
    self.replicate_period_ms = replicate_period_ms
    # CTE performance.fsync_mode ('durable' / 'deferred'); None = default.
    self.fsync_mode = fsync_mode
    # Profile 'tiered': three small tiers per node so ordinary workloads
    # overflow the upper ones -- RAM (ram_mb), a fast file tier (fast_mb)
    # and a slow file tier (disk_gb) -- with `organizer` migrating blobs
    # between them every organizer_period_ms while tests read and write.
    self.ram_mb = ram_mb
    self.fast_mb = fast_mb
    self.organizer = organizer
    self.organizer_period_ms = organizer_period_ms
    # CTE targets.neighborhood: each node's CTE registers the disk tiers of
    # this many nodes (itself and the next ones), so a blob may be placed
    # on a neighbor's device.
    self.neighborhood = neighborhood
    # Profile 'ares_tiers': four real device tiers per node -- RAM (ram_mb),
    # NVMe (fast_mb, under local_root), SATA SSD (ssd_mb) and HDD (disk_gb)
    # -- each a separate CTE target on its own device, for tiering studies.
    self.ssd_mb = ssd_mb
    self.ssd_root = ssd_root or f'/mnt/ssd/{user}/clio_fs_suite'
    self.hdd_root = hdd_root or f'/mnt/hdd/{user}/clio_fs_suite'
    self.agents = {}
    # Interpreter the per-node agent runs under. agent.py needs Python 3.7+;
    # where the system python3 is older (3.6 on Aurora's compute image) point
    # CLIO_SUITE_PYTHON at a newer one that every node can reach.
    self.python = os.environ.get('CLIO_SUITE_PYTHON', '/usr/bin/python3')
    self.agent_py = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 'agent.py')
    os.makedirs(run_dir, exist_ok=True)
    self.conf = os.path.join(run_dir, 'clio_server.yaml')
    self.hostfile = os.path.join(run_dir, 'hostfile')

  # -- configuration -------------------------------------------------------

  def env_for_runtime_probe_silence(self):
    """The liveness probe silence (seconds) the runtimes run with: how long a
    node may be quiet before it is probed and, failing, declared dead."""
    return str(getattr(self, 'probe_silence_s', 0) or
               os.environ.get('CLIO_SUITE_PROBE_SILENCE_S', '10'))

  def env(self):
    """Environment every daemon/mount/agent on a node runs with."""
    e = {
        'CLIO_SERVER_CONF': self.conf,
        'CLIO_WITH_RUNTIME': '0',
        'CLIO_IPC_MODE': 'SHM',
        'CLIO_MEMFD_DIR': f'{self.local_root}/memfd',
        # Test-only partition hook (see partition()): absent file = none.
        'CLIO_TEST_PARTITION_FILE': f'{self.local_root}/test_partition',
        # Test-only crash hook (see arm_kill_after_free()): absent = none.
        'CLIO_TEST_KILL_AFTER_FREE_FILE':
            f'{self.local_root}/test_kill_after_free',
        # Test-only inode flush interleaving (see arm_inode_flush_delay()).
        'CLIO_TEST_INODE_FLUSH_DELAY_FILE':
            f'{self.local_root}/test_inode_flush_delay',
        # Test-only tag-name add delay (see arm_name_add_delay()).
        'CLIO_TEST_NAME_ADD_DELAY_FILE':
            f'{self.local_root}/test_name_add_delay',
        # Test-only hold of an owner's replacing write (arm_replace_hold()).
        'CLIO_TEST_REPLACE_FILE': f'{self.local_root}/test_replace',
        # Test-only late hand-backs (hold_pushes()).
        'CLIO_TEST_LATE_PUSH_FILE': f'{self.local_root}/test_late_push',
        'CLIO_TEST_HOLD_FLUSH_FILE': f'{self.local_root}/test_hold_flush',
        # Test-only: the write-back cache's saves fail (fail_saves()).
        'CLIO_TEST_CACHE_FLUSH_FAIL_FILE':
            f'{self.local_root}/test_cache_flush_fail',
        # Test-only: no peer says whether it holds a newer inode record
        # (silence_peers()).
        'CLIO_TEST_PEER_RECORD_FAIL_FILE':
            f'{self.local_root}/test_peer_record',
        # Test-only: copies a stand-in holds go stale all the time
        # (keep_losing_peers()).
        'CLIO_TEST_PEER_LOSS_FILE': f'{self.local_root}/test_peer_loss',
        'CLIO_TEST_REFUSE_SHM_DROP_FILE':
            f'{self.local_root}/test_refuse_drop',
        'CLIO_TEST_HOLD_SHM_LAND_FILE': f'{self.local_root}/test_hold_land',
        # Test-only: a size taken over from another node's record is applied
        # late (delay_reconcile()).
        'CLIO_TEST_RECONCILE_DELAY_FILE':
            f'{self.local_root}/test_reconcile_delay',
        # Test-only: marks of deleted files that fit no file
        # (mark_other_birth()).
        'CLIO_TEST_GONE_BIRTH_FILE': f'{self.local_root}/test_gone_birth',
        'CLIO_TEST_FLUSH_FAIL_FILE': f'{self.local_root}/test_flush_fail',
        # Test-only hold of creates half done at the home (hold_creates()).
        'CLIO_TEST_CREATE_HOLD_FILE': f'{self.local_root}/test_create_hold',
        # Test-only hold of the search for a missing "/" (hold_root()).
        'CLIO_TEST_ROOT_HOLD_FILE': f'{self.local_root}/test_root_hold',
        'CLIO_TEST_FSYNC_SIZE_FAIL_FILE':
            f'{self.local_root}/test_fsync_size_fail',
        'CLIO_TEST_FSYNC_NOSPACE_FILE':
            f'{self.local_root}/test_fsync_nospace',
        # Test-only: a stand-in waits at a named point (hold_standin())
        'CLIO_TEST_STANDIN_FILE': f'{self.local_root}/test_standin',
        # Test-only: the shm cache's buffered writes count as not landed
        # (hold_land()).
        'CLIO_TEST_HOLD_LAND_FILE': f'{self.local_root}/test_hold_barrier',
        # Test-only: a fenced size raise cannot probe pages (fail_probe()).
        'CLIO_TEST_PROBE_FAIL_FILE': f'{self.local_root}/test_probe_fail',
        # Hooks set for the whole run: delays (CLIO_TEST_*_DELAY_MS) and the
        # controls of the peer lease tests.
        **{v: x for v, x in os.environ.items()
           if re.fullmatch(r'CLIO_TEST_(\w+_DELAY_MS|PEER_LEASE)', v)},
        'CTP_LOG_LEVEL': os.environ.get('CLIO_SUITE_LOG_LEVEL', 'warning'),
        'PATH': f'{self.bin_dir}:/usr/bin:/bin:/usr/sbin:/sbin',
        # The login shell's LD_LIBRARY_PATH (e.g. another build's bin dir)
        # would override the binaries' RUNPATH and load mismatched libs.
        # CLIO_SUITE_LD_LIBRARY_PATH appends directories the binaries need
        # and carry no RUNPATH for (e.g. the compiler's runtime libraries on
        # a system where they come from a module, not /usr/lib).
        'LD_LIBRARY_PATH': ':'.join(filter(None, [
            self.bin_dir, os.environ.get('CLIO_SUITE_LD_LIBRARY_PATH')])),
    }
    # Failure detection: the runtime defaults (30 s silence + 30 s retry per
    # send) ride out restarts but stall every op on a dead node for 30 s;
    # a filesystem deployment wants a prompt EIO. Overridable per run.
    for k in ('CLIO_WTC_TRACE', 'CLIO_CTE_TRACE_PUT'):  # tracing (debug)
      if os.environ.get(k):
        e[k] = os.environ[k]
    e['CLIO_PROBE_SILENCE_S'] = self.env_for_runtime_probe_silence()
    e['CLIO_NET_RETRY_TIMEOUT_S'] = os.environ.get(
        'CLIO_SUITE_NET_RETRY_TIMEOUT_S', '10')
    e['CLIO_NET_DEAD_FAIL_FAST'] = os.environ.get(
        'CLIO_SUITE_NET_DEAD_FAIL_FAST', '1')
    if self.attr_cache_s is not None:
      e['CLIO_FUSE_ATTR_CACHE_S'] = str(self.attr_cache_s)
    # The mount names no filesystem: CLIO_FS_POOL is the composed pool, and
    # the runtime loads the client of whichever chimod runs it (#1518).
    e['CLIO_FS_POOL'] = self.fs_pool_name()
    # CLIO_SUITE_PASS_<NAME>=v exports <NAME>=v to every daemon, mount and
    # agent (e.g. CLIO_SUITE_PASS_CLIO_ALLOW_PTRACE=1 to gdb -p a daemon).
    for k, v in os.environ.items():
      if k.startswith('CLIO_SUITE_PASS_'):
        e[k[len('CLIO_SUITE_PASS_'):]] = v
    # Write-back is eventually consistent: data a node wrote is visible on
    # the others once flushed, and fsync is how a workload asks for that.
    # The agents then behave like such a workload: every file they wrote is
    # fsynced before it is closed. Write-through needs no fsync (its writes
    # are visible at once), so those runs keep checking that.
    if self.cache == 'write_back':
      e['CLIO_SUITE_FSYNC_ON_CLOSE'] = '1'
    e.update(self.extra_env)
    return e

  def env_prefix(self):
    return ' '.join(f'{k}={shlex.quote(v)}' for k, v in self.env().items())

  def safe_member_path(self, k):
    """Backing file of safe_bdev member k (0-based) on every node.
    Disk death is injected by creating `<path>.fail` (see kill_disk)."""
    return f'{self.local_root}/data/safe_m{k}.dat'

  def safe_compose(self):
    """Compose entries for profile 'safe' (empty otherwise): SAFE_MEMBERS
    file bdevs and the safe_bdev array over them, node-local on every node,
    each with an allocation log so a restart recovers its state."""
    if self.profile != 'safe':
      return ''
    lr = self.local_root
    per_member_gb = self.safe_member_gb()
    out = ''
    members = ''
    for k in range(SAFE_MEMBERS):
      pid = SAFE_MEMBER_POOL_MAJOR + k
      out += (f'  - mod_name: clio_bdev\n'
              f'    pool_name: "{self.safe_member_path(k)}"\n'
              f'    pool_query: local\n'
              f'    pool_id: "{pid}.0"\n'
              f'    bdev_type: file\n'
              f'    capacity: "{per_member_gb}GB"\n'
              f'    alloc_log: "{lr}/data/safe_m{k}.alog"\n')
      parity = 'true' if k >= SAFE_MEMBERS - SAFE_PARITY else 'false'
      members += (f'      - pool_name: "{self.safe_member_path(k)}"\n'
                  f'        pool_id_major: {pid}\n'
                  f'        node_id: 0\n'
                  f'        parity: {parity}\n')
    out += (f'  - mod_name: clio_safe_bdev\n'
            f'    pool_name: "{lr}/data/safe_array"\n'
            f'    pool_query: local\n'
            f'    pool_id: "{SAFE_POOL_ID}"\n'
            f'    max_failures: {SAFE_PARITY}\n'
            # Intents reach the kernel before data, not the disk: the suite
            # crashes processes (SIGKILL), never power, and the per-write
            # fsync would make the safe profile 10x slower on small files.
            f'    intent_sync: false\n'
            f'    alloc_log: "{lr}/data/safe_array.alog"\n'
            f'    members:\n' + members)
    return out

  def kill_disk(self, host, k):
    """Make safe_bdev member k on `host` fail every I/O from now on (the file
    bdev's test fault injection), as a disk dying under load would."""
    return sh(host, f'touch {self.safe_member_path(k)}.fail', timeout=30)

  def safe_member_gb(self):
    """Capacity (GiB) of each safe_bdev member: disk_gb over the data
    members, rounded up."""
    return max(1, -(-self.disk_gb // (SAFE_MEMBERS - SAFE_PARITY)))

  def replace_disk(self, host, k, gen=1):
    """Swap failed member k on `host` for a fresh disk and rebuild onto it
    (clio_safe_bdev_recover -> RecoverBdev on the running array).

    Args:
      host: node whose array is repaired.
      k: the failed member (0-based).
      gen: replacement generation; picks a fresh file and pool id.
    Returns:
      (rc, output) of the tool; rc 0 when the rebuild completed.
    """
    lr = self.local_root
    new_id = f'{SAFE_MEMBER_POOL_MAJOR + 100 * gen + k}.0'
    cap = self.safe_member_gb() << 30
    cmd = (f'{self.env_prefix()} timeout 1800 '
           f'{self.bin_dir}/clio_safe_bdev_recover --array {SAFE_POOL_ID} '
           f'--failed {SAFE_MEMBER_POOL_MAJOR + k}.0 '
           f'--member {lr}/data/safe_m{k}_r{gen}.dat --capacity {cap} '
           f'--new-id {new_id}')
    return sh(host, cmd, timeout=1830)

  def rebuild_disk_inplace(self, host, k):
    """Rebuild failed member k of `host`'s array onto the SAME member pool
    (the operator swapped the drive at the same path while the node was
    down, so the member pool now fronts a blank disk): RecoverBdev with the
    failed id as the new id. Returns (rc, output) of the tool."""
    lr = self.local_root
    mid = f'{SAFE_MEMBER_POOL_MAJOR + k}.0'
    cap = self.safe_member_gb() << 30
    cmd = (f'{self.env_prefix()} timeout 1800 '
           f'{self.bin_dir}/clio_safe_bdev_recover --array {SAFE_POOL_ID} '
           f'--failed {mid} --member {self.safe_member_path(k)} '
           f'--capacity {cap} --new-id {mid}')
    return sh(host, cmd, timeout=1830)

  def add_disk(self, host, gen=1, as_parity=False):
    """Plug a brand-new drive into `host`'s running array (AddBdev, no
    rebuild): a data member grows capacity, a parity member raises the
    tolerance. Returns (rc, output) of clio_safe_bdev_recover --add."""
    lr = self.local_root
    kind = 'parity' if as_parity else 'data'
    new_id = f'{SAFE_MEMBER_POOL_MAJOR + 500 + gen}.0'
    cap = self.safe_member_gb() << 30
    cmd = (f'{self.env_prefix()} timeout 600 '
           f'{self.bin_dir}/clio_safe_bdev_recover --array {SAFE_POOL_ID} '
           f'--add {kind} --member {lr}/data/safe_add{gen}.dat '
           f'--capacity {cap} --new-id {new_id}')
    return sh(host, cmd, timeout=630)

  def revive_disk(self, host, k):
    """Undo kill_disk: the member's device answers again."""
    return sh(host, f'rm -f {self.safe_member_path(k)}.fail', timeout=30)

  def write_config(self):
    """Generate the hostfile and the server config (with compose)."""
    with open(self.hostfile, 'w') as f:
      for h in self.hosts:
        f.write(f'{h}{self.net_suffix}\n')
    lr = self.local_root
    # 'safe' is the tiered profile whose slow tier is a safe_bdev array of
    # SAFE_MEMBERS file bdevs (SAFE_PARITY of them parity) on each node.
    tiered = self.profile in ('tiered', 'safe', 'ares_tiers')
    ram_cap = f'{self.ram_mb}MB' if tiered else f'{self.ram_gb}GB'
    storage = []       # persistent core devices
    ram_storage = []   # volatile core devices
    if tiered or self.ram_gb > 0:  # ram_gb 0: disk tier only (#1116)
      ram_storage.append(
          f'      - path: "ram::clio_fs_ram"\n'
          f'        bdev_type: "ram"\n'
          f'        capacity_limit: "{ram_cap}"\n'
          f'        score: 1.0\n')
    perf = ''
    chain = ''
    fs_next = '512.0'
    fs_extra = ''
    stream_extra = ''
    if tiered:
      storage.append(
          f'      - path: "{lr}/data/cte_fast_tier.dat"\n'
          f'        bdev_type: "file"\n'
          f'        capacity_limit: "{self.fast_mb}MB"\n'
          f'        score: 0.6\n'
          f'        persistence_level: "temporary"\n')
    if self.profile == 'ares_tiers':
      storage.append(
          f'      - path: "{self.ssd_root}/data/cte_ssd_tier.dat"\n'
          f'        bdev_type: "file"\n'
          f'        capacity_limit: "{self.ssd_mb}MB"\n'
          f'        score: 0.4\n'
          f'        persistence_level: "temporary"\n')
    if self.profile == 'safe':
      storage.append(
          f'      - path: "{lr}/data/safe_array"\n'
          f'        existing_pool_id: "{SAFE_POOL_ID}"\n'
          f'        existing_pool_module: "clio_safe_bdev"\n'
          f'        capacity_limit: "{self.disk_gb}GB"\n'
          f'        score: 0.2\n'
          # Without a persistence level the CTE registers the array as a
          # VOLATILE tier, and flushes/relocations (which need level >= 1)
          # never place anything on it: writes fill the fast tier and then
          # fail ENOSPC with the array empty (#1119).
          f'        persistence_level: "long_term"\n')
    if self.profile in ('persistent', 'persistent_norepl', 'tiered', 'safe',
                        'ares_tiers'):
      disk_dir = (f'{self.hdd_root}/data' if self.profile == 'ares_tiers'
                  else f'{lr}/data')
      if self.profile != 'safe':
        storage.append(
            f'      - path: "{disk_dir}/cte_disk_tier.dat"\n'
            f'        bdev_type: "file"\n'
            f'        capacity_limit: "{self.disk_gb}GB"\n'
            f'        score: 0.2\n'
            f'        persistence_level: "temporary"\n')
      perf = (f'    performance:\n'
              f'      metadata_log_path: "{lr}/data/cte_metadata_log"\n'
              f'      transaction_log_capacity: "{WAL_CAPACITY}"\n')
      shards = os.environ.get('CLIO_SUITE_WAL_SHARDS')
      if shards:
        perf += f'      metadata_log_shards: {int(shards)}\n'
      if self.fsync_mode:
        perf += f'      fsync_mode: "{self.fsync_mode}"\n'
      # Each node persists its own hash-owned slice of the namespace, and
      # the file sizes / pending appends of the streams it homes.
      fs_extra = f'    metadata_log_path: "{lr}/data/cfs_namespace_log"\n'
      stream_extra = f'    log_path: "{lr}/data/cte_stream_log"\n'
    # Write-back only: the cache (not the core) flushes dirty RAM copies to
    # disk every flush_period_ms; write-through ignores it.
    flush_period_ms = 10000
    # New dirty data that starts a flush (MiB); unset: the module's default.
    dirty_mb = os.environ.get('CLIO_FS_SUITE_FLUSH_DIRTY_MB', '')
    dirty_mb = f'    flush_dirty_mb: {dirty_mb}\n' if dirty_mb else ''
    # Writes this large (KiB) skip the write-back cache; unset: the default.
    around = os.environ.get('CLIO_FS_SUITE_WRITE_AROUND_KB', '')
    if around and self.cache == 'write_back':
      dirty_mb += f'    write_around_kb: {around}\n'
    if self.profile == 'persistent_norepl':
      # Nothing but fsync may move bytes off the RAM tier: no replica on the
      # disk tier, and the periodic volatile->disk flush pushed out an hour.
      flush_period_ms = 3600000
    # The data reorganizer is its own chimod (571.0) driving the core over
    # Local tasks; its policy keys go in its own compose entry, not the core's.
    reorganizer = ''
    if tiered:
      flush_period_ms = 2000
      reorganizer = ('  - mod_name: clio_cte_data_reorganizer\n'
                     '    pool_name: clio_cte_data_reorganizer\n'
                     '    pool_query: local\n'
                     '    pool_id: "571.0"\n'
                     '    core_pool_id: "512.0"\n'
                     f'    organizer: "{self.organizer}"\n'
                     f'    organizer_period_ms: {self.organizer_period_ms}\n')
    # single_fs stores straight into the core chain.
    single_fs = self.fs_backend in ('single_fs', 'shm_single')
    if self.profile in ('persistent', 'tiered', 'safe', 'ares_tiers') and \
        not single_fs and self.replication != 'none':
      # Replicated = 2 copies of each byte, one per node: the remote copy
      # covers losing a node (and the device it sat on), so a local
      # persistent replica on top (num_replicas) only doubled every byte
      # again (#1460). CLIO_NUM_REPLICAS overrides it (measurements).
      # 'local' is that replica alone, copied periodically (the module's
      # default period).
      only_local = self.replication == 'local'
      local_replicas = int(os.environ.get('CLIO_NUM_REPLICAS',
                                          '1' if only_local else '0'))
      period_ms = self.replicate_period_ms or (50 if only_local else 0)
      logs = os.environ.get('CLIO_SUITE_HANDOFF_LOG', '')
      chain = ('  - mod_name: clio_cte_replication\n'
               '    pool_name: clio_cte_replication\n'
               '    pool_query: local\n'
               '    pool_id: "561.0"\n'
               '    next_pool_id: "512.0"\n'
               f'    num_replicas: {local_replicas}\n'
               f'    replicate_period_ms: {period_ms}\n'
               '    cache_score: 1.0\n'
               '    replica_score: 0.2\n'
               f'    remote_copies: {0 if only_local else REMOTE_COPIES}\n'
               # Without it the module's default applies (handoff_log()).
               # CLIO_SUITE_HANDOFF_LOG=none measures what the lists cost.
               + (f'    handoff_log_path: "{logs}"\n' if logs else ''))
      fs_next = '561.0'
    targets = (f'    targets:\n'
               f'      neighborhood: {self.neighborhood}\n'
               f'      default_target_timeout_ms: 30000\n'
               f'      poll_period_ms: 5000\n'
               f'      failover_to_successor: true\n')
    # Each core states its role with `durability`. With a persistent
    # tier: a persistent core (512.0) and a volatile RAM core (540.0) behind
    # a policy cache (567.0; write-back by default, which owns flushing;
    # --cache write_thru for the write-through module). RAM only: one volatile
    # core and no policy cache.
    if storage:
      cores = ('  - mod_name: clio_cte_core\n'
               '    pool_name: cte_main\n'
               '    pool_query: local\n'
               '    pool_id: "512.0"\n'
               '    durability: persistent\n'
               '    storage:\n'
               f"{''.join(storage)}{perf}"
               '    dpe:\n'
               '      dpe_type: "max_bw"\n'
               f'{targets}')
      if ram_storage:
        cores += ('  - mod_name: clio_cte_core\n'
                  '    pool_name: cte_volatile\n'
                  '    pool_query: local\n'
                  '    pool_id: "540.0"\n'
                  '    durability: volatile\n'
                  '    storage:\n'
                  f"{''.join(ram_storage)}"
                  '    dpe:\n'
                  '      dpe_type: "max_bw"\n'
                  '    targets:\n'
                  '      neighborhood: 1\n')
        cache_mod = f'clio_cte_core_persist_{self.cache}'
        top = (f'  - mod_name: {cache_mod}\n'
               f'    pool_name: {cache_mod}\n'
               '    pool_query: local\n'
               '    pool_id: "567.0"\n'
               '    next_volatile: "540.0"\n'
               f'    next_persistent: "{fs_next}"\n'
               f'    flush_period_ms: {flush_period_ms}\n' + dirty_mb)
        top_id = '567.0'
      else:
        top, top_id = '', fs_next
    else:
      cores = ('  - mod_name: clio_cte_core\n'
               '    pool_name: cte_main\n'
               '    pool_query: local\n'
               '    pool_id: "512.0"\n'
               '    durability: volatile\n'
               '    storage:\n'
               f"{''.join(ram_storage)}"
               '    dpe:\n'
               '      dpe_type: "max_bw"\n'
               f'{targets}')
      top, top_id = '', fs_next
    # The shm cache (pool 568.0) sits on the chain top, below whatever
    # composes above it (clio-fs, stream), as in clio_default.yaml: every
    # clio-fs tag and blob operation passes through it. Data mode: it caches
    # the bytes as well as the metadata, so a write completes as a copy into
    # the segment (written through in the background) and a read of cached
    # bytes needs no task. Sized to hold a whole Linux checkout and more:
    # CLIO_FS_SUITE_SHM_CACHE_GB segment (default 8) and 1M entries.
    # CLIO_FS_SUITE_SHM_FLUSH_DEPTH sets how many batches it writes at once.
    # CLIO_FS_SUITE_SHM_CACHE=0 leaves it out (the chain then ends at
    # top_id as before). CLIO_FS_SUITE_SHM_FILL_MAX_READ overrides the
    # cache's fill_max_read (0: every read miss fills, the pre-#1469 rule).
    # single_fs composes over it too (#1442 fixed: a fill that found no
    # room left a cached size of 0).
    if os.environ.get('CLIO_FS_SUITE_SHM_CACHE', '1') != '0':
      shm_cache = ('  - mod_name: clio_cte_core_shm_cache_writethru\n'
                   '    pool_name: clio_cte_core_shm_cache_writethru\n'
                   '    pool_query: local\n'
                   '    pool_id: "568.0"\n'
                   f'    next_pool_id: "{top_id}"\n'
                   '    md_only: false\n'
                   '    capacity: "'
                   f'{os.environ.get("CLIO_FS_SUITE_SHM_CACHE_GB", "8")}G"\n'
                   '    max_blobs: 1048576\n'
                   + (f'    fill_max_read: "{fmr}"\n' if (fmr := os.environ.get(
                       'CLIO_FS_SUITE_SHM_FILL_MAX_READ')) else '')
                   + (f'    flush_depth: {fdep}\n' if (fdep := os.environ.get(
                       'CLIO_FS_SUITE_SHM_FLUSH_DEPTH')) else '')
                   + f'    sharer_log_path: "{lr}/data/cte_wtc_sharers"\n')
      top_id = '568.0'
    else:
      shm_cache = ''
    fs_mod = self.fs_pool_name()
    # hash_fs stores its directory blocks below the caches: straight on the
    # persistent core (or the replication chimod over it), one durable put
    # per commit. CLIO_FS_SUITE_META_POOL=0 keeps them on the data chain.
    if (self.fs_backend in ('hash', 'shm_hash') and storage and
        os.environ.get('CLIO_FS_SUITE_META_POOL', '1') != '0'):
      fs_extra += f'    meta_pool_id: "{fs_next}"\n'
    if single_fs:
      # The single_fs chimod's container owns the namespace, journal and
      # page cache over the top of the core chain (shm_singlefs: over the
      # shm cache, which is then the top).
      pools = (f'  - mod_name: {fs_mod}\n'
               f'    pool_name: {fs_mod}\n'
               f'    pool_query: local\n'
               f'    pool_id: "590.0"\n'
               f'    next_pool_id: "{top_id}"\n')
    else:
      pools = (f'  - mod_name: clio_cte_stream\n'
               f'    pool_name: clio_cte_stream\n'
               f'    pool_query: local\n'
               f'    pool_id: "565.0"\n'
               f'    next_pool_id: "{top_id}"\n'
               f'    staging_pool_id: "{fs_next}"\n'
               f'{stream_extra}'
               f'  - mod_name: {fs_mod}\n'
               f'    pool_name: {fs_mod}\n'
               f'    pool_query: local\n'
               f'    pool_id: "560.0"\n'
               f'    next_pool_id: "{top_id}"\n'
               f'    stream_pool_id: "565.0"\n'
               f'{fs_extra}')
    cfg = f"""# Generated by clio_fs_suite/cluster.py -- profile {self.profile}
memory:
  main_segment_size: auto
  client_data_segment_size: 4GB
networking:
  port: {self.port}
  hostfile: {self.hostfile}
  wait_for_restart: 60
  wait_for_restart_poll_period: 1
runtime:
  num_threads: {self.num_threads}
  queue_depth: 1024
  conf_dir: {lr}/conf
compose:
{self.safe_compose()}{cores}{reorganizer}{chain}{top}{shm_cache}{pools}"""
    with open(self.conf, 'w') as f:
      f.write(cfg)

  def fs_pool_name(self):
    """The filesystem pool (and chimod) the --fs-backend composes."""
    return {'hash': 'clio_cte_hash_fs',
            'shm_hash': 'clio_cte_shm_hashfs',
            'single_fs': 'clio_cte_single_fs',
            'shm_single': 'clio_cte_shm_singlefs'}.get(
                self.fs_backend, 'clio_cte_hash_fs')

  # -- per-node lifecycle --------------------------------------------------
  def log_path(self, host, what):
    d = os.path.join(self.run_dir, 'logs')
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f'{host}.{what}.log')

  def handoff_log(self):
    """Base path of the replication module's lists (its default), without
    the container's suffix."""
    return f'{self.local_root}/data/cte_metadata_log.handoff_561.0'

  def wipe(self, host):
    """Remove all node-local state (storage, WAL, memfd links)."""
    self.force_unmount(host)
    self.signal_recorded(host, 'fuse', 'KILL')
    self.signal_recorded(host, 'runtime', 'KILL')
    sh(host, f'sleep 0.5; '
             f'rm -rf {self.local_root}/data {self.local_root}/memfd '
             f'{self.local_root}/conf {self.local_root}/test_partition '
             f'{self.local_root}/test_replace '
             f'{self.local_root}/test_late_push '
             f'{self.local_root}/test_hold_flush '
             f'{self.local_root}/test_peer_record '
             f'{self.local_root}/test_root_hold '
             f'{self.local_root}/test_hold_store_ids '
             f'{self.local_root}/test_fsync_nospace '
             f'{self.local_root}/test_hold_barrier '
             f'{self.local_root}/test_probe_fail; '
             f'mkdir -p {self.local_root}/data; {self.seal_mnt_cmd()}'
             + (f'; rm -rf {self.ssd_root}/data {self.hdd_root}/data; '
                f'mkdir -p {self.ssd_root}/data {self.hdd_root}/data'
                if self.profile == 'ares_tiers' else ''),
       timeout=60)

  def seal_mnt_cmd(self):
    """Shell snippet leaving an EMPTY raw mountpoint (only when nothing is
    mounted there; fusermount needs it writable, so it cannot be sealed). A test op that runs after its FUSE mount died
    must fail loudly -- otherwise it silently writes into the node-local
    directory underneath and later runs read that junk back as if it were
    clio-fs state."""
    m = self.mnt
    return (f'if ! grep -q " {m} " /proc/self/mountinfo; then '
            f'chmod -R u+w {m} 2>/dev/null; rm -rf {m}; mkdir -p {m}; fi')

  def start_runtime(self, host, fresh=False):
    """Launch `clio_run start` detached on host. It recovers the node's
    persistent state; fresh=True passes --fresh (discard it, start empty).
    With runtime='embedded' the FUSE daemon is the runtime: start it."""
    if self.runtime == 'embedded':
      self._launch_fuse(host)
      return
    log = self.log_path(host, 'runtime')
    args = 'start --fresh' if fresh else 'start'
    # Never start over a daemon that has not finished exiting (see
    # kill_runtime): it would fail to bind and runtime_up would be fooled.
    # A SIGKILLed daemon in the middle of a safe_bdev rebuild has been seen
    # to hold its port for over 2 minutes (I/O in flight): every node's
    # restart then failed to bind (reliability7). Wait for the process AND
    # its listening socket, up to 180 s.
    t0 = time.time()
    while time.time() - t0 < 180:
      rc, _ = sh(host, f'ss -ltn | grep -q ":{self.port} "', timeout=20)
      if not self.runtime_pid(host) and rc != 0:
        break
      time.sleep(0.5)
    # CLIO_SUITE_GDB=1 runs the daemon under gdb and dumps every thread's
    # stack into the runtime log if it crashes (silent SIGSEGV otherwise).
    # Record how the daemon ended: runtimes have died silently mid-test
    # (no log line, no core: ulimit -c is 0 on Ares) and the cause was
    # unknowable. rc 137 = SIGKILL (ours, or the OOM killer), 139 = SIGSEGV,
    # 134 = abort.
    # (nohup on the wrapper: SIGHUP stays ignored for clio_run, as before.)
    inner = (f'{self.env_prefix()} {self._gdb("runtime")}'
             f'{self.bin_dir}/clio_run {args} --no-viz </dev/null '
             f'>>{log} 2>&1 & echo $! > {self.pid_file("runtime")}; wait $!; '
             f'echo "=== $(date) clio_run exited rc=$?" >>{log}')
    cmd = f'nohup sh -c {shlex.quote(inner)} </dev/null >/dev/null 2>&1 &'
    sh(host, f'echo "=== {time.ctime()} clio_run {args}" >> {log}; {cmd}')

  def gdb_prefix(self):
    """Command prefix running a daemon under gdb when CLIO_SUITE_GDB=1: a
    crash (or a SIGUSR2 sent to a hung daemon) then dumps every thread's
    stack into the daemon's log instead of dying silently."""
    return self._gdb('1')

  def _gdb(self, which):
    want = os.environ.get('CLIO_SUITE_GDB', '')
    if want not in ('1', which):
      return ''
    return ('gdb -q -batch -nx -ex "set startup-with-shell off" '
            '-ex "handle SIGUSR1 nostop noprint pass" '
            '-ex "handle SIGPIPE nostop noprint pass" '
            '-ex run -ex "thread apply all bt 25" --args ')

  def runtime_up(self, host, timeout=180):
    """Wait until the daemon on host listens on its port."""
    t0 = time.time()
    while time.time() - t0 < timeout:
      rc, _ = sh(host, f'ss -ltn | grep -q ":{self.port} "', timeout=20)
      if rc == 0:
        return True
      time.sleep(1)
    return False

  # Daemons are signalled only by the PIDs this cluster recorded when it
  # started them. Other agents and users run clio daemons as the same user on
  # the same nodes; matching by process name killed theirs.
  _PID_NEEDLE = {'runtime': 'clio_run', 'fuse': 'clio_cte_fuse'}

  def pid_file(self, what):
    """Node-local file holding the PID of this cluster's `what` daemon.
    @param what 'runtime' or 'fuse'
    @return its path under local_root"""
    return f'{self.local_root}/{what}.pid'

  def recorded_pids(self, host, what):
    """The recorded PID of `what` on host, if that process is still ours.
    The PID is checked against /proc/<pid>/cmdline (binary and, for FUSE,
    this cluster's mount point) so a recycled PID is never signalled.
    @param host node name
    @param what 'runtime' or 'fuse'
    @return [pid] or []"""
    needle = self._PID_NEEDLE[what]
    if what == 'fuse':
      needle = self.mnt
    rc, out = sh(host, f'p=$(cat {self.pid_file(what)} 2>/dev/null); '
                       f'[ -n "$p" ] && tr "\\0" " " < /proc/$p/cmdline '
                       f'2>/dev/null | grep -qF -- {shlex.quote(needle)} && '
                       f'echo $p')
    return [int(x) for x in out.split()] if rc == 0 and out.strip() else []

  def signal_recorded(self, host, what, sig):
    """Send `sig` to this cluster's `what` daemon on host, if it runs.
    @param host node name
    @param what 'runtime' or 'fuse'
    @param sig signal name, e.g. 'KILL' or 'TERM'"""
    for pid in self.recorded_pids(host, what):
      sh(host, f'kill -{sig} {pid}')

  def runtime_pid(self, host):
    if self.runtime == 'embedded':
      return self.fuse_pid(host)
    return self.recorded_pids(host, 'runtime')

  def stop_runtime(self, host, timeout=60):
    """Graceful `clio_run stop`; falls back to SIGKILL after timeout."""
    if self.runtime == 'embedded':
      self.unmount(host)
      return True
    sh(host, f'{self.env_prefix()} timeout {timeout} '
             f'{self.bin_dir}/clio_run stop', timeout=timeout + 15)
    t0 = time.time()
    while time.time() - t0 < timeout and self.runtime_pid(host):
      time.sleep(1)
    if self.runtime_pid(host):
      self.kill_runtime(host)
      return False
    return True

  def tables_made_empty(self, host):
    """How many directories' tables were on no node and made anew, empty.
    @param host the node asked
    @return {container: count}"""
    out = sh(host, f'{self.env_prefix()} timeout 30 {self.bin_dir}/clio_run '
                   'monitor --once --query '
                   'pool_stats://560.0:broadcast:tables_made_empty',
             timeout=45)[1]
    return {int(c): int(k) for c, k in
            re.findall(r'container (\d+): (\d+)', out)}

  def copy_lists(self, host):
    """Sizes of what each container keeps in memory about its copies.
    @param host the node asked
    @return {container: {'missed', 'unknown', 'compared'}}"""
    out = sh(host, f'{self.env_prefix()} timeout 30 {self.bin_dir}/clio_run '
                   'monitor --once --query '
                   'pool_stats://561.0:broadcast:copy_lists', timeout=45)[1]
    return {int(c): json.loads(a) for c, a in
            re.findall(r'container (\d+): (\{.*\})', out)}

  def partition(self, host, node_ids):
    """Make `host`'s daemon unable to send to `node_ids` (test hook:
    CLIO_TEST_PARTITION_FILE; takes effect within ~0.5 s)."""
    ids = ' '.join(str(i) for i in node_ids)
    sh(host, f'echo "{ids}" > {self.local_root}/test_partition')

  def arm_kill_after_free(self, host, pattern=''):
    """Make `host`'s daemon SIGKILL itself right after it next frees the
    blocks of a blob whose name matches `pattern` (a regex; '' = any blob).
    Test hook CLIO_TEST_KILL_AFTER_FREE_FILE (#1513)."""
    sh(host, f'printf "%s\\n" {shlex.quote(pattern)} '
             f'> {self.local_root}/test_kill_after_free')

  def disarm_kill_after_free(self, host):
    """Undo arm_kill_after_free() on `host`."""
    sh(host, f'rm -f {self.local_root}/test_kill_after_free')

  def arm_inode_flush_delay(self, host, ino, us):
    """Make `host`'s hash_fs hold inode `ino` (st_ino, the packed id) for
    `us` microseconds before each store of its record, and make a flush
    waiting on another task's store of it check what it owes right after
    that store ends, then wait us/3 before looking again -- the window in
    which a third task takes the record (#1514). Test hook
    CLIO_TEST_INODE_FLUSH_DELAY_FILE; takes effect within ~0.5 s."""
    sh(host, f'echo "{int(ino)} {int(us)}" > '
             f'{self.local_root}/test_inode_flush_delay')

  def disarm_inode_flush_delay(self, host):
    """Undo arm_inode_flush_delay() on `host`."""
    sh(host, f'rm -f {self.local_root}/test_inode_flush_delay')

  def arm_name_add_delay(self, host, prefix, ms):
    """Make `host`'s hash_fs hold every tag-name batch that adds a name
    starting with `prefix` for `ms` milliseconds before sending it: the
    window in which another container's later rename or unlink of the same
    name reaches the CTE first (#1519). Test hook
    CLIO_TEST_NAME_ADD_DELAY_FILE; takes effect within ~0.5 s."""
    sh(host, f'echo {shlex.quote(prefix)} {int(ms)} > '
             f'{self.local_root}/test_name_add_delay')

  def disarm_name_add_delay(self, host):
    """Undo arm_name_add_delay() on `host`."""
    sh(host, f'rm -f {self.local_root}/test_name_add_delay')

  def arm_replace_hold(self, host, ms, fail=()):
    """Make `host` hold the first put, the first truncate and the first delete
    that replace a blob a stand-in still owes it for `ms` milliseconds, then
    fail those whose kind is in `fail` (test hook CLIO_TEST_REPLACE_FILE)."""
    self.disarm_replace_hold(host)
    sh(host, f'echo "{int(ms)} {",".join(fail)}" > '
             f'{self.local_root}/test_replace')

  def disarm_replace_hold(self, host):
    """Undo arm_replace_hold() on `host`."""
    sh(host, f'rm -rf {self.local_root}/test_replace '
             f'{self.local_root}/test_replace.*')

  def hold_flushes(self, host, hold):
    """Hold `host`'s write-back cache flushes while `hold` (test hook
    CLIO_TEST_HOLD_FLUSH_FILE)."""
    sh(host, ('touch' if hold else 'rm -f') +
       f' {self.local_root}/test_hold_flush', timeout=30)

  def fail_flushes(self, host, on):
    """Fail the writes `host`'s shared-memory cache has buffered when they are
    flushed, while `on` (test hook CLIO_TEST_FLUSH_FAIL_FILE). Without that
    cache nothing would fail: the test does not apply."""
    if os.environ.get('CLIO_FS_SUITE_SHM_CACHE', '1') == '0':
      from suite import TestUnsupported
      raise TestUnsupported('its failures are made in the shared-memory cache')
    sh(host, ('touch' if on else 'rm -f') +
       f' {self.local_root}/test_flush_fail', timeout=30)

  def fail_saves(self, host, on):
    """While `on`, nothing `host`'s write-back cache holds in memory reaches
    its disk, and every save fails (test hook
    CLIO_TEST_CACHE_FLUSH_FAIL_FILE)."""
    if self.ram_gb == 0:
      from suite import TestUnsupported
      raise TestUnsupported('there is no write-back cache without a RAM tier')
    sh(host, ('touch' if on else 'rm -f') +
       f' {self.local_root}/test_cache_flush_fail', timeout=30)

  def hold_creates(self, host, at):
    """Hold every create `host` is the home of, unanswered, once the new inode
    is 'stored' or its name is too ('named'); or every truncate, once its
    new size is in the size log only ('resized'), or every change of a
    name starting with 'held_' before it is made ('located'), or every create
    once its name is stored but no other node was told ('untold'). None lets
    them go (test hook CLIO_TEST_CREATE_HOLD_FILE)."""
    f = f'{self.local_root}/test_create_hold'
    sh(host, f'echo {at} > {f}.new && mv {f}.new {f}' if at else f'rm -f {f}',
       timeout=30)

  def hold_root(self, host, at):
    """Hold `host`'s search for the record of "/", if it lacks it, before it
    asks the other nodes ('ask') or before it uses what they said ('answer').
    None lets it go (test hook CLIO_TEST_ROOT_HOLD_FILE; hash_fs only)."""
    f = f'{self.local_root}/test_root_hold'
    sh(host, f'echo {at} > {f}.new && mv {f}.new {f}' if at else f'rm -f {f}',
       timeout=30)

  def fail_syncs_nospace(self, host, on):
    """Answer the syncs of `host`'s mount as if the store were full while
    `on` (test hook CLIO_TEST_FSYNC_NOSPACE_FILE)."""
    sh(host, ('touch' if on else 'rm -f') +
       f' {self.local_root}/test_fsync_nospace', timeout=30)

  def fail_size_syncs(self, host, on):
    """Let no fsync on `host`'s mount store a file's size while `on` (test
    hook CLIO_TEST_FSYNC_SIZE_FAIL_FILE; hash_fs only)."""
    sh(host, ('touch' if on else 'rm -f') +
       f' {self.local_root}/test_fsync_size_fail', timeout=30)

  def hold_land(self, host, hold):
    """Make `host`'s shm cache report its buffered writes as not landed to
    a truncate's land barrier while `hold` (test hook
    CLIO_TEST_HOLD_LAND_FILE)."""
    sh(host, ('touch' if hold else 'rm -f') +
       f' {self.local_root}/test_hold_barrier', timeout=30)

  def fail_probe(self, host, fail):
    """Make every page probe of a fenced size raise on `host` fail while
    `fail` (test hook CLIO_TEST_PROBE_FAIL_FILE)."""
    sh(host, ('touch' if fail else 'rm -f') +
       f' {self.local_root}/test_probe_fail', timeout=30)

  def hold_pushes(self, host, ops):
    """Hold every hand-back of the kinds in `ops` ("write", "delete",
    "truncate") that arrives at `host`, as if it were still on its way
    (test hook CLIO_TEST_LATE_PUSH_FILE). [] releases them."""
    f = f'{self.local_root}/test_late_push'
    sh(host, f'echo "{" ".join(ops)}" > {f}' if ops else f'rm -f {f}')

  def silence_peers(self, host, on):
    """While on, `host` gets no answer when it asks the other nodes for a
    newer inode record (test hook CLIO_TEST_PEER_RECORD_FAIL_FILE)."""
    f = f'{self.local_root}/test_peer_record'
    sh(host, f'touch {f}' if on else f'rm -f {f}')

  def keep_losing_peers(self, host, on):
    """While on, `host` behaves as if peers were declared dead all the time:
    what it serves as a stand-in goes stale between any two uses (test hook
    CLIO_TEST_PEER_LOSS_FILE)."""
    f = f'{self.local_root}/test_peer_loss'
    sh(host, f'touch {f}' if on else f'rm -f {f}')

  def hold_landing(self, host, on):
    """While on, `host`'s shm cache lands none of its written batches (test
    hook CLIO_TEST_HOLD_SHM_LAND_FILE)."""
    f = f'{self.local_root}/test_hold_land'
    sh(host, f'touch {f}' if on else f'rm -f {f}')

  def refuse_drops(self, host, on):
    """While on, `host` doesn't drop cached pages other nodes tell it to, and
    says so (test hook CLIO_TEST_REFUSE_SHM_DROP_FILE)."""
    f = f'{self.local_root}/test_refuse_drop'
    sh(host, f'touch {f}' if on else f'rm -f {f}')

  def mark_other_birth(self, host, on):
    """While on, `host` marks the files deleted in an outage as if their ids
    belonged to other files by now (test hook CLIO_TEST_GONE_BIRTH_FILE)."""
    f = f'{self.local_root}/test_gone_birth'
    sh(host, f'touch {f}' if on else f'rm -f {f}')

  def delay_reconcile(self, host, ms):
    """Make `host` wait `ms` milliseconds before it sets a file's size from a
    record another node wrote; 0 ends it (test hook
    CLIO_TEST_RECONCILE_DELAY_FILE)."""
    f = f'{self.local_root}/test_reconcile_delay'
    sh(host, f'echo {int(ms) * 1000} > {f}' if ms else f'rm -f {f}')

  def hold_standin(self, host, point):
    """Test hook CLIO_TEST_STANDIN_FILE. What `host` does for a dead node
    waits at `point`, right before it changes something, until the point is
    None again: 'install' (a split's new half, on its way to its home),
    'split' (of a directory block), 'size' (truncate) or 'load' (before it
    reads a directory block, which changes nothing). At
    'row' (a name) it waits only until the node is back."""
    f = f'{self.local_root}/test_standin'
    sh(host, f'echo {point} > {f}.new && mv {f}.new {f}' if point
       else f'rm -f {f}')

  def fail_tier(self, host):
    """Make every I/O on `host`'s disk tier fail (fault-injection marker)."""
    # CTE names the backing file after its node: <path>_node<k>.
    return sh(host, f'for f in {self.local_root}/data/cte_disk_tier.dat_node'
                    f'*[0-9]; do touch $f.fail; done')

  def revive_tier(self, host):
    """Undo fail_tier() on `host`."""
    return sh(host, f'rm -f {self.local_root}/data/'
                    f'cte_disk_tier.dat_node*.fail')

  def heal(self, host):
    """Undo partition() on `host`."""
    sh(host, f'rm -f {self.local_root}/test_partition')

  def kill_runtime(self, host, sig='KILL', wait_s=180):
    """Signal the daemon; for SIGKILL also wait until it has exited and
    released its port. A SIGKILLed daemon can take seconds to die (a big
    address space, I/O in flight): a restart in that window failed to bind
    ("Failed to initialize Clio runtime") while runtime_up() saw the dying
    process's socket and reported the node up (reliability6)."""
    if self.runtime == 'embedded':
      self.signal_recorded(host, 'fuse', sig)
      if sig == 'KILL':
        self.force_unmount(host)
      return
    self.signal_recorded(host, 'runtime', sig)
    if sig != 'KILL':
      return
    t0 = time.time()
    while time.time() - t0 < wait_s:
      rc, _ = sh(host, f'ss -ltn | grep -q ":{self.port} "', timeout=20)
      if not self.runtime_pid(host) and rc != 0:
        return
      time.sleep(0.5)

  def mount(self, host, timeout=90):
    """Start clio_cte_fuse on host and wait for a usable mount. Embedded:
    start_runtime already launched it (it is the runtime); just wait."""
    if self.runtime == 'embedded' and self.fuse_pid(host):
      return self._wait_mount(host, timeout)
    self._launch_fuse(host)
    return self._wait_mount(host, timeout)

  def _launch_fuse(self, host):
    """Start clio_cte_fuse detached on host (embedded: with the runtime
    in-process, CLIO_WITH_RUNTIME=1)."""
    log = self.log_path(host, 'fuse')
    # Any mount still at the mountpoint is a stale one (dead daemon): the
    # setuid fusermount3 then fails with EACCES on it. Clear it first.
    for _ in range(10):
      rc, _ = sh(host, f'grep -q " {self.mnt} " /proc/self/mountinfo')
      if rc != 0:
        break
      self.force_unmount(host)
      time.sleep(0.5)
    embed = ' CLIO_WITH_RUNTIME=1' if self.runtime == 'embedded' else ''
    sh(host, f'{self.seal_mnt_cmd()}; echo "=== {time.ctime()} mount" >> {log};'
             f' {self.env_prefix()}{embed} nohup {self._gdb("fuse")}'
             f'{self.bin_dir}/clio_cte_fuse '
             f'{self.mnt} -f {os.environ.get("CLIO_SUITE_FUSE_ARGS", "")} '
             f'</dev/null >>{log} 2>&1 & echo $! > {self.pid_file("fuse")}')

  def _wait_mount(self, host, timeout):
    """Wait until host's mount answers stat."""
    t0 = time.time()
    while time.time() - t0 < timeout:
      rc, _ = sh(host, f'grep -q " {self.mnt} " /proc/self/mountinfo && '
                       f'timeout 20 stat -f {self.mnt} >/dev/null',
                 timeout=40)
      if rc == 0:
        return True
      time.sleep(1)
    return False

  def fuse_pid(self, host):
    return self.recorded_pids(host, 'fuse')

  def force_unmount(self, host):
    """Abort the FUSE connection (unsticks D-state callers), lazy-unmount."""
    script = (
        f'for m in $(awk \'$5=="{self.mnt}" {{split($3,a,":"); print a[2]}}\' '
        f'/proc/self/mountinfo); do echo 1 > /sys/fs/fuse/connections/$m/abort'
        f' 2>/dev/null; done; fusermount3 -u -z {self.mnt} 2>/dev/null; true')
    sh(host, script, timeout=30)

  def unmount(self, host):
    """Clean unmount, then make sure the fuse process is gone."""
    sh(host, f'timeout 30 fusermount3 -u {self.mnt}', timeout=45)
    t0 = time.time()
    while time.time() - t0 < 20 and self.fuse_pid(host):
      time.sleep(0.5)
    if self.fuse_pid(host):
      self.force_unmount(host)
      self.signal_recorded(host, 'fuse', 'KILL')

  def kill_fuse(self, host):
    self.signal_recorded(host, 'fuse', 'KILL')
    self.force_unmount(host)

  # -- agents --------------------------------------------------------------
  def agent(self, host):
    a = self.agents.get(host)
    if a is None or a.dead:
      if a is not None:
        a.close()
      a = AgentConn(host, self.agent_py, self.env_prefix(), self.python)
      self.agents[host] = a
    return a

  def close_agents(self):
    for a in self.agents.values():
      a.close()
    self.agents = {}

  # -- whole-cluster -------------------------------------------------------
  def space_needs_mb(self):
    """{directory: MB} the file tiers and logs need on each node."""
    lr = self.local_root
    need = {lr: 1024}  # WALs, journals, memfd slack
    tiered = self.profile in ('tiered', 'safe', 'ares_tiers')
    if tiered:
      need[lr] += self.fast_mb
    if self.profile == 'ares_tiers':
      need[self.ssd_root] = self.ssd_mb
      need[self.hdd_root] = self.disk_gb * 1024
    elif self.profile != 'ram':
      need[lr] += self.disk_gb * 1024
    if self.profile == 'safe':
      # The drive tests create more member files next to the array: a
      # replacement for a dead member and up to two plugged-in drives, each
      # one member in size (the replacement failed ENOSPC on a node the
      # preflight had passed).
      need[lr] += 3 * self.disk_gb * 1024 // SAFE_MEMBERS
    return need

  def check_space(self):
    """Hosts whose devices lack room for the tiers: {host: problem}.

    Ares NVMe drives are shared and have been found 93-100% full; a disk
    tier that cannot grow made a whole leg fail ENOSPC (reliability1/3)."""
    need = self.space_needs_mb()
    paths = ' '.join(need)

    def chk(h):
      # mkdir first and on its own: a device that is missing, read-only or
      # not ours fails here, and its error line must not be parsed as df
      # output (it crashed this check with a ValueError on ares-comp-16).
      rc, out = sh(h, f'mkdir -p {paths}', timeout=30)
      if rc != 0:
        return f'cannot create tier directories: {out.strip()[-300:]}'
      rc, out = sh(h, f'df -Pm {paths} | tail -n +2', timeout=30)
      if rc != 0:
        return f'df failed: {out[-200:]}'
      # A df data row: six fields with a numeric "available" column. The
      # device name is not a path on tmpfs or a network filesystem.
      lines = [ln for ln in out.strip().splitlines()
               if len(ln.split()) >= 6 and ln.split()[3].isdigit()]
      if len(lines) != len(need):
        return f'unexpected df output: {out.strip()[-300:]}'
      have = {}
      for p, ln in zip(need, lines):
        f = ln.split()
        dev, avail = f[0], int(f[3])
        have.setdefault(dev, [avail, 0])[1] += need[p]
      bad = [f'{d} {a} MB free, needs {n}' for d, (a, n) in have.items()
             if a < n * 1.1]
      return '; '.join(bad)
    res = parallel(chk, self.hosts)
    return {h: str(r) for h, r in zip(self.hosts, res)
            if isinstance(r, Exception) or r}

  def up(self, wipe=True):
    """Bring every node up; return (ok, message). wipe=True is a new
    deployment: its data is removed and every daemon starts --fresh."""
    self.write_config()
    if wipe:
      parallel(self.wipe, self.hosts)
      short = self.check_space()
      if short:
        return False, ('not enough free space for the configured tiers '
                       '(a full device fails writes ENOSPC/EIO and every '
                       f'test after it): {short}')
    parallel(lambda h: self.start_runtime(h, fresh=wipe), self.hosts)
    ups = parallel(self.runtime_up, self.hosts)
    bad = [h for h, ok in zip(self.hosts, ups) if ok is not True]
    if bad:
      return False, f'runtime did not come up on {bad}'
    # Compose happens inside start; give the pools a moment on every node.
    time.sleep(3)
    mounts = parallel(self.mount, self.hosts)
    bad = [h for h, ok in zip(self.hosts, mounts) if ok is not True]
    if bad:
      return False, f'mount failed on {bad}'
    return True, 'ok'

  def down(self, graceful=True):
    self.close_agents()
    parallel(self.unmount, self.hosts)
    if graceful:
      parallel(self.stop_runtime, self.hosts)
    else:
      parallel(self.kill_runtime, self.hosts)
    parallel(lambda h: self.signal_recorded(h, 'runtime', 'KILL'), self.hosts)

  def health(self):
    """Return {host: problem} for nodes whose mount or daemon is not OK."""
    def chk(h):
      if not self.runtime_pid(h):
        return 'runtime not running'
      if not self.fuse_pid(h):
        return 'fuse not running'
      rc, out = sh(h, f'grep -q " {self.mnt} " /proc/self/mountinfo && '
                      f'timeout 15 stat -f {self.mnt} >/dev/null && '
                      f'timeout 15 ls {self.mnt} >/dev/null', timeout=40)
      return None if rc == 0 else f'mount unusable rc={rc} {out[-200:]}'
    res = parallel(chk, self.hosts)
    return {h: r for h, r in zip(self.hosts, res) if r}
