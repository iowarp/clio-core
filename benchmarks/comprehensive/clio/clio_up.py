#!/usr/bin/env python3
"""Bring a clio filesystem up or down on N nodes with the clio_fs_suite
Cluster (the same daemons, compose and mounts the correctness suite
validates), for the benchmark harness.

  clio_up.py up|down <backend> <run_dir> <host1> [host2 ...]

<backend>: hash (hash_fs, CLIO_FS_BACKEND=hash), filesystem (the
filesystem module), single_fs (one node, namespace in the FUSE daemon), shm_single
(single_fs with its data path through the shm write-through cache).
Env: CLIO_BIN (build bin dir, required), CLIO_DISK_GB (persistent tier per
node, default 48), CLIO_LOCAL_ROOT (default /mnt/nvme/$USER/clio_bench;
the mount is <root>/mnt), CLIO_REPLICATION (none | remote, default none:
one copy of every byte, as DAOS runs with oclass SX rd_fac:0; remote adds
the replication chimod's local replica and one remote copy), CLIO_RUNTIME
(separate | embedded, default separate: embedded runs the runtime inside
the FUSE daemon, no clio_run). Prints READY
when every node's mount is up.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE = os.path.join(HERE, '..', '..', '..', 'context-transfer-engine',
                     'test', 'integration', 'clio_fs_suite')
sys.path.insert(0, os.path.abspath(SUITE))
from cluster import Cluster, parallel, sh  # noqa: E402


def make_cluster(backend, run_dir, hosts):
  """Cluster with the suite's persistent write-back profile.

  @param backend   hash | shm_hash | filesystem | single_fs | shm_single
  @param run_dir   NFS directory for the config and daemon logs
  @param hosts     node names (the 40 GbE names are derived by Cluster)
  @return a Cluster object (not yet started)
  """
  user = os.environ.get('USER', 'user')
  root = os.environ.get('CLIO_LOCAL_ROOT', f'/mnt/nvme/{user}/clio_bench')
  return Cluster(hosts, os.environ['CLIO_BIN'], run_dir,
                 profile='persistent', cache='write_back',
                 disk_gb=int(os.environ.get('CLIO_DISK_GB', '48')),
                 local_root=root, fs_backend=backend,
                 replication=os.environ.get('CLIO_REPLICATION', 'none'),
                 runtime=os.environ.get('CLIO_RUNTIME', 'separate'))


def main():
  """Parse argv, run up or down, print READY / DOWN."""
  if len(sys.argv) < 5 or sys.argv[1] not in ('up', 'down'):
    print(__doc__)
    sys.exit(2)
  op, backend, run_dir, hosts = sys.argv[1], sys.argv[2], sys.argv[3], \
      sys.argv[4:]
  cl = make_cluster(backend, run_dir, hosts)
  if op == 'up':
    ok, msg = cl.up(wipe=True)
    print(f'up ok={ok} {msg} mnt={cl.mnt}', flush=True)
    if not ok:
      cl.down(graceful=False)
      sys.exit(1)
    print('READY', flush=True)
    return
  cl.down(graceful=False)
  parallel(cl.wipe, cl.hosts)
  # Free the node-local tiers for the next system on these nodes.
  parallel(lambda h: sh(h, f'rm -rf {cl.local_root}', timeout=600),
           cl.hosts)
  print('DOWN', flush=True)


if __name__ == '__main__':
  main()
