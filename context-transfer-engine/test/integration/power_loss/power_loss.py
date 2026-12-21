#!/usr/bin/env python3
"""Power-loss check of a single-node clio-fs store (single_fs).

  power_loss.py <run dir> <host> [--seconds N] [--images N] [--seed N]

1. Traces every write and sync the runtime makes to its store (trace_io.cc)
   while processes create, write, overwrite, truncate, fsync and delete files
   on a small tier, so that freed extents are reused quickly.
2. Picks instants, builds for each one state of the store that a power loss
   then could leave (image.py), starts the runtime on it and mounts it.
3. Checks every image:
   - a file that was fsynced is there with everything the fsync covered,
     unless a later delete or truncate had begun;
   - no file shows a byte of another file: each block is zero or its own.

CLIO_BIN names the binaries, CLIO_PL_LIB the built trace_io library. The
harness of clio_fs_suite (cluster.py) starts and stops the daemons. Run it
with CLIO_SUITE_PASS_CLIO_TEST_NO_EXTENT_HOLD=1 for the control.
Exit code: 0 all images pass, 1 some fail, 2 the check itself is broken.
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import shutil
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'clio_fs_suite'))
import image  # noqa: E402
from cluster import Cluster, sh  # noqa: E402

BLOCK = 4096
STAMP = struct.Struct('<8sIII')  # magic, file id, block number, version
MAGIC = b'PLBLOCK1'
MAX_BLOCKS = 256
FILES_EACH = 48


def block(uid, idx, ver):
  """@return the 4 KiB that block `idx` of file `uid` holds at a version"""
  s = STAMP.pack(MAGIC, uid, idx, ver)
  return (s + bytes(32 - len(s))) * (BLOCK // 32)


class Writer:
  """One workload process; logs what it did with CLOCK_MONOTONIC times."""

  def __init__(self, mnt, log, me, seed):
    self.rng = random.Random(seed * 1000 + me)
    self.dir = os.path.join(mnt, f'w{me}')
    self.log = open(f'{log}.{me}', 'w', buffering=1)
    self.next = me * 1000000 + 1
    self.files = {}  # uid -> [version per block]
    os.makedirs(self.dir, exist_ok=True)

  def note(self, what, uid, **kw):
    """Log an event with the time now."""
    self.log.write(json.dumps(dict(t=time.monotonic_ns(), op=what, uid=uid,
                                   **kw)) + '\n')

  def path(self, uid):
    """@return a file's path"""
    return os.path.join(self.dir, str(uid))

  def write(self, uid, first, n, flags=0):
    """Write n blocks at a new version, then fsync half of the time."""
    vers = self.files[uid]
    vers.extend([0] * (first + n - len(vers)))
    for i in range(first, first + n):
      vers[i] += 1
    self.note('write', uid, first=first, n=n)
    fd = os.open(self.path(uid), os.O_WRONLY | flags, 0o644)
    data = b''.join(block(uid, i, vers[i]) for i in range(first, first + n))
    if os.pwrite(fd, data, first * BLOCK) != len(data):
      raise OSError('short write')
    if self.rng.random() < 0.5:
      os.fsync(fd)
      self.note('fsync', uid, vers=list(vers))
    os.close(fd)

  def step(self):
    """One random operation."""
    r = self.rng
    if len(self.files) < FILES_EACH or r.random() < 0.3:
      uid, self.next = self.next, self.next + 1
      self.files[uid] = []
      self.write(uid, 0, r.choice((1, 4, 16, 64, MAX_BLOCKS)), os.O_CREAT)
    uid = r.choice(list(self.files))
    what = r.random()
    if len(self.files) > FILES_EACH or what < 0.3:
      self.note('unlink', uid)
      os.unlink(self.path(uid))
      del self.files[uid]
    elif what < 0.45:
      size = r.randint(0, len(self.files[uid]))
      self.note('truncate', uid, size=size)
      os.truncate(self.path(uid), size * BLOCK)
      del self.files[uid][size:]
    else:
      size = len(self.files[uid])
      first = r.randint(0, size)
      self.write(uid, first, r.randint(1, MAX_BLOCKS + 16 - first))


def workload(mnt, log, me, seed, stop):
  """Run one writer until `stop` is set."""
  w = Writer(mnt, log, me, seed)
  while not stop.is_set():
    try:
      w.step()
    except OSError as e:
      if e.errno != 28:  # a full store is part of the workload
        raise
      for uid in list(w.files)[:8]:
        w.note('unlink', uid)
        os.unlink(w.path(uid))
        del w.files[uid]


def history(log, nproc):
  """@return {uid: [events in order]} of every writer"""
  out = {}
  for me in range(nproc):
    with open(f'{log}.{me}') as f:
      for line in f:
        e = json.loads(line)
        out.setdefault(e['uid'], []).append(e)
  return out


def promised(events, t):
  """What an image of instant `t` must hold of one file.

  @return versions per block that an fsync covered and nothing later may have
    undone; None if the file may be missing
  """
  vers, later = None, []
  for e in events:
    if e['t'] > t:
      break
    if e['op'] == 'fsync':
      vers, later = list(e['vers']), []
    else:
      later.append(e)
  if vers is None or any(e['op'] == 'unlink' for e in later):
    return None
  for e in later:
    if e['op'] == 'truncate':
      del vers[e['size']:]
  return vers


def check_file(path, uid, vers):
  """Check one file of a mounted image. @return a list of complaints"""
  bad = []
  try:
    with open(path, 'rb') as f:
      data = f.read()
  except OSError as e:
    return [f'{uid}: unreadable ({e})'] if vers is not None else []
  for i in range((len(data) + BLOCK - 1) // BLOCK):
    b = data[i * BLOCK:(i + 1) * BLOCK]
    if not any(b):
      if vers is not None and i < len(vers) and vers[i] > 0:
        bad.append(f'LOST {uid} block {i}: zeroes, fsynced version {vers[i]}')
      continue
    magic, got, idx, ver = STAMP.unpack_from(b)
    if magic != MAGIC or got != uid or idx != i or \
        b != block(uid, i, ver)[:len(b)]:
      bad.append(f'FOREIGN {uid} block {i}: shows file {got} block {idx}')
    elif vers is not None and i < len(vers) and ver < vers[i]:
      bad.append(f'LOST {uid} block {i}: version {ver}, fsynced {vers[i]}')
  if vers is not None and len(data) < len(vers) * BLOCK:
    bad.append(f'LOST {uid}: {len(data)} bytes, fsynced {len(vers) * BLOCK}')
  return bad


def check_mount(mnt, hist, t, nproc):
  """Check every file of a mounted image. @return a list of complaints"""
  bad = []
  for me in range(nproc):
    d = os.path.join(mnt, f'w{me}')
    there = set(os.listdir(d)) if os.path.isdir(d) else set()
    for uid, events in hist.items():
      if uid // 1000000 != me:
        continue
      vers = promised(events, t)
      if str(uid) in there:
        bad += check_file(os.path.join(d, str(uid)), uid, vers)
      elif vers is not None:
        bad.append(f'LOST {uid}: the file is gone')
  return bad


def same_files(a, b):
  """@return names of the files in `a` that differ from those in `b`"""
  out = []
  for base, _, names in os.walk(a):
    for n in names:
      p = os.path.join(base, n)
      q = os.path.join(b, os.path.relpath(p, a))
      if subprocess.run(['cmp', '-s', p, q]).returncode != 0:
        out.append(os.path.relpath(p, a))
  return out


def record(cl, host, args, log):
  """Run the workload on a traced runtime and kill it.

  @return (history, first and last instant to crash at)
  """
  cl.up(wipe=True)
  begin = time.monotonic_ns()
  stop = mp.Event()
  ps = [mp.Process(target=workload, args=(cl.mnt, log, i, args.seed, stop))
        for i in range(args.procs)]
  for p in ps:
    p.start()
  time.sleep(args.seconds)
  stop.set()
  for p in ps:
    p.join()
  end = time.monotonic_ns()
  if any(p.exitcode != 0 for p in ps):
    sys.exit(2)
  time.sleep(8)  # let the runtime go idle: no write is in flight at the kill
  cl.kill_runtime(host)
  cl.unmount(host)
  return history(log, args.procs), begin, end


def check_image(cl, host, img, hist, t, nproc):
  """Start the runtime on an image, mount it and check it.

  @return a list of complaints
  """
  data = f'{cl.local_root}/data'
  shutil.rmtree(data, ignore_errors=True)
  shutil.move(img, data)
  try:
    cl.start_runtime(host)
    for _ in range(600):
      if sh(host, f'ss -ltn | grep -q ":{cl.port} "', timeout=20)[0] == 0:
        break
      time.sleep(0.1)
    if not cl.mount(host):
      return ['the image does not mount']
    return check_mount(cl.mnt, hist, t, nproc)
  finally:
    cl.unmount(host)
    cl.kill_runtime(host)


def main():
  """Record, then check images. See the module's description."""
  ap = argparse.ArgumentParser()
  ap.add_argument('run')
  ap.add_argument('host')
  ap.add_argument('--seconds', type=int, default=20)
  ap.add_argument('--images', type=int, default=40)
  ap.add_argument('--procs', type=int, default=8)
  ap.add_argument('--seed', type=int, default=1)
  ap.add_argument('--root', default=os.environ.get('CLIO_LOCAL_ROOT'))
  args = ap.parse_args()
  data, work = f'{args.root}/data', f'{args.root}_pl'
  shutil.rmtree(work, ignore_errors=True)
  os.makedirs(work)
  trace, log = f'{work}/trace', f'{work}/hist'
  env = {'LD_PRELOAD': os.environ['CLIO_PL_LIB'], 'CLIO_PL_DIR': data,
         'CLIO_PL_LOG': trace, 'CLIO_BDEV_AIO': 'posix'}
  for k, v in env.items():
    os.environ[f'CLIO_SUITE_PASS_{k}'] = v
  make = lambda: Cluster([args.host], os.environ['CLIO_BIN'], args.run,
                         profile='persistent', cache='write_back', disk_gb=1,
                         local_root=args.root, fs_backend='single_fs',
                         replication='none', runtime='separate')
  cl = make()
  hist, begin, end = record(cl, args.host, args, log)
  for k in env:
    del os.environ[f'CLIO_SUITE_PASS_{k}']
  cl = make()
  recs = image.load(trace)
  print(f'trace: {len(recs)} records, '
        f'{sum(r[0] == image.SYNC for r in recs)} syncs, {len(hist)} files',
        flush=True)
  rng = random.Random(args.seed)
  # The trace is complete only if replaying all of it gives the store itself.
  dev = image.Device(data)
  for r in recs:
    dev.apply(r)
  dev.image(f'{work}/all', rng, keep=1)
  diff = same_files(f'{work}/all', data)
  if diff:
    print(f'the trace does not reproduce: {diff}')
    sys.exit(2)
  shutil.rmtree(f'{work}/all')
  times = sorted(rng.randint(begin, end) for _ in range(args.images))
  dev, at, failed = image.Device(data), 0, 0
  for n, t in enumerate(times):
    while at < len(recs) and recs[at][4] <= t:
      dev.apply(recs[at])
      at += 1
    used = dev.image(f'{work}/img', rng)
    bad = check_image(cl, args.host, f'{work}/img', hist, t, args.procs)
    failed += bool(bad)
    print(f'image {n} at {(t - begin) / 1e6:.0f} ms: '
          f'{"FAIL" if bad else "ok"} {len(bad)} {bad[:3]} '
          f'kept={used if bad else ""}', flush=True)
  print(f'POWERLOSS images={len(times)} failed={failed}', flush=True)
  shutil.rmtree(work)
  sys.exit(1 if failed else 0)


if __name__ == '__main__':
  main()
