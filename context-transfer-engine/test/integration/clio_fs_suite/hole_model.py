"""Random writes into the holes of one file from several processes, checked
byte for byte against a model in shared memory.

A filesystem that answers reads of never-written ranges without asking its
store must never do so for a range some write touched: with the kernel's
writeback cache the wrong zeros would be written back over the data. So the
writes here are unaligned, share pages between processes, and are mixed with
reads, page drops, mmap stores, truncates and renames.
"""

import mmap
import os
import random
import time

REGION = 16 << 10  # bytes one lock covers in the 'locked' rounds


def _first_diff(got, want, base):
  """Describe the first differing byte, or None when equal."""
  if got == want:
    return None
  n = min(len(got), len(want))
  i = next((k for k in range(n) if got[k] != want[k]), n)
  return (f'byte {base + i}: got {got[i:i + 8].hex()} want '
          f'{want[i:i + 8].hex()} (lengths {len(got)}/{len(want)})')


def _range(rng, size, mode, rank, procs, strip):
  """A random unaligned range: anywhere, or inside a strip `rank` owns."""
  if mode == 'locked':
    off = rng.randrange(size)
    return off, min(size - off, rng.choice([1, 100, 5000, 47008, 70000]))
  nstrips = size // strip
  s = rng.randrange(rank, nstrips, procs)
  lo = rng.randrange(strip)
  return s * strip + lo, rng.randint(1, strip - lo)


def _worker(path, model, size, mode, rank, procs, strip, ops, seed, locks,
            hard):
  """Run `ops` random operations; returns None or a description."""
  rng = random.Random(seed)
  fd = os.open(path, os.O_RDWR)
  mm = mmap.mmap(fd, size)
  # hard: more stores through the map and page drops, half of them unsynced
  # (what kept a page from being read before its write landed, #1814).
  by_map, drops, syncs = (0.2, 0.85, 0.93) if hard else (0.08, 0.97, 0.97)
  try:
    for k in range(ops):
      off, n = _range(rng, size, mode, rank, procs, strip)
      held = []
      if mode == 'locked':
        held = locks[off // REGION:(off + n - 1) // REGION + 1]
        for l in held:
          l.acquire()
      try:
        what = rng.random()
        if what < 0.55:
          data = rng.randbytes(n)
          model[off:off + n] = data
          if what < by_map:
            mm[off:off + n] = data
          elif os.pwrite(fd, data, off) != n:
            return f'short write at {off}+{n}'
        else:
          if what > drops:
            if what > syncs:
              os.fdatasync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
          d = _first_diff(os.pread(fd, n, off), model[off:off + n], off)
          if d:
            return f'{mode} rank {rank} op {k}: {d}'
      finally:
        for l in held:
          l.release()
  finally:
    mm.close()
    os.close(fd)
  return None


def _spawn(nprocs, fn):
  """Run fn(rank) in forked processes; returns the non-None results."""
  kids = []
  for r in range(nprocs):
    rfd, wfd = os.pipe()
    pid = os.fork()
    if pid == 0:
      out = 'died'
      try:
        os.close(rfd)
        out = fn(r) or ''
      except BaseException as e:  # noqa: BLE001 -- reported to the parent
        out = f'{type(e).__name__}: {e}'
      os.write(wfd, out.encode()[:4000])
      os._exit(0)
    os.close(wfd)
    kids.append((pid, rfd))
  bad = []
  for pid, rfd in kids:
    with os.fdopen(rfd, 'rb') as f:
      msg = f.read().decode()
    _, st = os.waitpid(pid, 0)
    if msg or st != 0:
      bad.append(msg or f'exit status {st}')
  return bad


def _check_all(path, model, size, drop):
  """Compare the whole file, from the store when `drop`."""
  fd = os.open(path, os.O_RDWR)
  try:
    if drop:
      os.fsync(fd)
      os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    return _first_diff(os.pread(fd, size + 10, 0), model[:size], 0)
  finally:
    os.close(fd)


def _reshape(path, model, size, rng):
  """Cut the file, grow it back (bytes past the cut read as zeros), and
  move it to another name. Returns the new path."""
  cut = rng.choice([0, rng.randrange(size)])
  os.truncate(path, cut)
  model[cut:size] = bytes(size - cut)
  fd = os.open(path, os.O_RDWR)
  if rng.random() < 0.5:
    os.posix_fallocate(fd, 0, size)
  else:
    os.ftruncate(fd, size)
  os.close(fd)
  os.link(path, path + '.l')
  os.unlink(path)
  os.rename(path + '.l', path + '.r')
  return path + '.r'


def run(dirpath, procs=6, rounds=8, size=6 << 20, ops=250, seed=1, hard=False,
        seconds=0):
  """
  Args: dirpath -- where the files go; procs -- writers; rounds -- files;
  size -- bytes of each; ops -- operations per writer and phase; seed;
  hard -- see _worker; seconds -- stop starting rounds after this (0: never).
  Returns: list of mismatches (empty: every byte matched).
  """
  import multiprocessing
  ctx = multiprocessing.get_context('fork')
  locks = [ctx.Lock() for _ in range(size // REGION + 1)]
  model = mmap.mmap(-1, size)
  rng = random.Random(seed)
  end = time.monotonic() + seconds
  for rnd in range(rounds):
    if seconds and time.monotonic() > end:
      break
    path = os.path.join(dirpath, f'h{rnd}')
    os.close(os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644))
    os.truncate(path, size)
    model[:] = bytes(size)
    mode = 'strips' if rnd % 2 == 0 else 'locked'
    strip = rng.choice([1000, 4097, 9001])
    for phase in range(3):
      if phase > 0:
        path = _reshape(path, model, size, rng)
      base = rng.randrange(1 << 30)
      bad = _spawn(procs, lambda r: _worker(
          path, model, size, mode, r, procs, strip, ops, base + r, locks, hard))
      for drop in (False, True):
        d = _check_all(path, model, size, drop)
        if d:
          bad.append(f'whole file (dropped={drop}): {d}')
      if bad:
        return [f'round {rnd} phase {phase} strip {strip}: {b}' for b in bad]
    os.unlink(path)
  return []


if __name__ == '__main__':
  import sys
  res = run(sys.argv[1], seed=int(sys.argv[2]) if len(sys.argv) > 2 else 1,
            rounds=int(sys.argv[3]) if len(sys.argv) > 3 else 8)
  print('\n'.join(res) or 'ok')
  sys.exit(1 if res else 0)
