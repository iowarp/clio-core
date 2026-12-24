#!/usr/bin/env python3
"""Upgrade and downgrade check of a clio filesystem across the WAL4 format
change (#1615), on one node, with the clio_fs_suite Cluster.

  compat.py <run_dir> <old_bin> <new_bin> [single_fs] [hash]

Run it ON the node (the mount is local). <old_bin> is a build before WAL4
(dev or main before the change), <new_bin> one with it. For each backend:

  A. old build: format, write files with fsync, SIGKILL the runtime and the
     FUSE daemon (the hard case: no clean stop, no final snapshot);
  B. new build (upgrade): mount, every fsynced file must read back; write
     more; check the core's WAL shards are WAL4 after the mount; SIGKILL;
  C. new build again: every file of A and B must read back;
  D. old build (downgrade): single_fs must refuse the store (layout 2);
     hash_fs cannot -- builds before the volume record do not read it -- so
     the script reports what that build shows. The release note says why.

Env as for benchmarks/comprehensive/clio/clio_up.py (CLIO_LOCAL_ROOT,
CLIO_DISK_GB ...). Prints one RESULT line per backend and step.
"""
import glob
import hashlib
import os
import socket
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'comprehensive', 'clio'))
os.environ.setdefault('CLIO_DISK_GB', '2')
os.environ.setdefault('CLIO_LOCAL_ROOT',
                      f"/mnt/nvme/{os.environ.get('USER', 'user')}/wal4_compat")

WAL3 = 0x57414C33
WAL4 = 0x57414C34


def cluster(backend, run_dir, bin_dir):
  """A Cluster on this node for one build.

  @param backend   single_fs | hash
  @param run_dir   directory for configs and logs
  @param bin_dir   the build's bin directory
  @return the Cluster
  """
  os.environ['CLIO_BIN'] = bin_dir
  from clio_up import make_cluster  # noqa: E402 (reads CLIO_BIN)
  return make_cluster(backend, run_dir, [socket.gethostname().split('.')[0]])


def write_files(mnt, tag, n):
  """Write n files with fsync; return {name: sha256}.

  @param mnt  mount point
  @param tag  name prefix
  @param n    how many
  @return digests of what was fsynced
  """
  os.makedirs(f'{mnt}/compat', exist_ok=True)
  out = {}
  for i in range(n):
    data = os.urandom(4096 + (i * 7919) % 300000)
    name = f'compat/{tag}_{i}'
    fd = os.open(f'{mnt}/{name}', os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.write(fd, data)
    os.fsync(fd)
    os.close(fd)
    out[name] = hashlib.sha256(data).hexdigest()
  dfd = os.open(f'{mnt}/compat', os.O_RDONLY)
  os.fsync(dfd)
  os.close(dfd)
  return out


def check_files(mnt, want):
  """Count the files that read back as written.

  @param mnt   mount point
  @param want  {name: sha256}
  @return (good, missing, wrong)
  """
  good = missing = wrong = 0
  for name, digest in want.items():
    try:
      with open(f'{mnt}/{name}', 'rb') as f:
        ok = hashlib.sha256(f.read()).hexdigest() == digest
    except OSError:
      missing += 1
      continue
    if ok:
      good += 1
    else:
      wrong += 1
  return good, missing, wrong


def wal_magics(root):
  """Format magic of every core WAL shard under root.

  @param root  CLIO_LOCAL_ROOT
  @return {path: magic}
  """
  out = {}
  for p in glob.glob(f'{root}/**/*.tag.[0-9]*', recursive=True) + \
      glob.glob(f'{root}/**/*.blob.[0-9]*', recursive=True):
    if '.bad.' in p or p.endswith('tmp') or '.stream' in p:
      continue
    with open(p, 'rb') as f:
      head = f.read(4)
    if len(head) == 4:
      out[p] = struct.unpack('<I', head)[0]
  return out


def hard_stop(cl, host):
  """SIGKILL the FUSE daemon and the runtime, and drop the mount."""
  cl.kill_fuse(host)
  cl.kill_runtime(host)
  os.system(f'fusermount3 -u -z {cl.mnt} 2>/dev/null')


def start(cl, host):
  """Start the runtime (not fresh: the store stays) and mount; return True
  if the mount is up."""
  cl.write_config()
  cl.start_runtime(host)
  return cl.runtime_up(host) and cl.mount(host)


def result(backend, step, ok, detail):
  """Print one RESULT line."""
  print(f'RESULT {backend} {step} {"PASS" if ok else "FAIL"} {detail}',
        flush=True)


def run_backend(backend, run_dir, old_bin, new_bin):
  """Steps A-D for one backend (see the module docstring)."""
  root = os.environ['CLIO_LOCAL_ROOT']
  old = cluster(backend, f'{run_dir}/{backend}_old', old_bin)
  host = old.hosts[0]
  ok, msg = old.up(wipe=True)
  if not ok:
    result(backend, 'A', False, f'old build up failed: {msg}')
    return
  want = write_files(old.mnt, 'old', 40)
  hard_stop(old, host)
  m = wal_magics(root)
  result(backend, 'A', bool(m) and all(v == WAL3 for v in m.values()),
         f'{len(want)} files; shards {sorted(set(hex(v) for v in m.values()))}')

  new = cluster(backend, f'{run_dir}/{backend}_new', new_bin)
  if not start(new, host):
    result(backend, 'B', False, 'new build did not mount the old store')
    hard_stop(new, host)
    return
  g, mi, w = check_files(new.mnt, want)
  want.update(write_files(new.mnt, 'new', 40))
  time.sleep(2)
  m = wal_magics(root)
  wal4 = bool(m) and all(v == WAL4 for v in m.values())
  result(backend, 'B', g == 40 and mi == 0 and w == 0,
         f'old files good={g} missing={mi} wrong={w}; shards WAL4={wal4}')
  hard_stop(new, host)

  if not start(new, host):
    result(backend, 'C', False, 'new build did not mount its own store')
    hard_stop(new, host)
    return
  g, mi, w = check_files(new.mnt, want)
  result(backend, 'C', g == len(want), f'good={g} missing={mi} wrong={w}')
  hard_stop(new, host)

  old = cluster(backend, f'{run_dir}/{backend}_old2', old_bin)
  mounted = start(old, host)
  if backend == 'single_fs':
    result(backend, 'D', not mounted,
           'older build refused the store' if not mounted
           else 'older build MOUNTED a layout-2 store')
  else:
    if mounted:
      g, mi, w = check_files(old.mnt, want)
      detail = f'older build mounted: good={g} missing={mi} wrong={w}'
    else:
      detail = 'older build did not mount'
    print(f'RESULT {backend} D REPORT {detail} (not refusable: see the '
          f'release note)', flush=True)
  hard_stop(old, host)


def main():
  """Parse argv and run each backend."""
  if len(sys.argv) < 4:
    print(__doc__)
    sys.exit(2)
  run_dir, old_bin, new_bin = sys.argv[1:4]
  backends = sys.argv[4:] or ['single_fs', 'hash']
  for b in backends:
    run_backend(b, run_dir, old_bin, new_bin)


if __name__ == '__main__':
  main()
