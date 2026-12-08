"""Producer/consumer over the POSIX interceptor (libclio_cte_posix.so).

Runs under LD_PRELOAD on one node. Every path holds a "clio::" component, so
the interceptor sends it to the clio-fs filesystem module instead of the
kernel. Only os.open/os.read/os.write/os.close are used, all of which the
interceptor wraps. This is the I/O pattern of the dtschedule producer/consumer
pipeline (#1226): every producer rank writes one file per step and closes it,
then publishes a marker. A consumer rank on another node waits for the marker
and reads the file back.

  write --dir D --rank R --steps S --size B
  read  --dir D --rank C --consumers N --ranks R --steps S --size B

Each reader prints one JSON line: {"rank", "files", "bad": [...]}.
"""

import argparse
import json
import os
import random
import struct
import sys
import time

CHUNK = 1 << 20


def _base(step, rank):
  """1 MiB of pseudo-random bytes that are unique to (step, rank)."""
  return random.Random(step * 100003 + rank).randbytes(CHUNK)


def _chunk(base, k, n):
  """Chunk k of a file: an 8-byte index, then the base bytes, n bytes long."""
  return (struct.pack('<Q', k) + base[8:])[:n]


def _name(d, step, rank, suffix='dat'):
  return f'{d}/step{step}_rank{rank}.{suffix}'


def _write(a):
  """Write one file per step, close it, then create its marker."""
  for s in range(a.steps):
    base = _base(s, a.rank)
    fd = os.open(_name(a.dir, s, a.rank), os.O_WRONLY | os.O_CREAT |
                 os.O_TRUNC, 0o644)
    off, k = 0, 0
    while off < a.size:
      n = min(CHUNK, a.size - off)
      buf = _chunk(base, k, n)
      w = 0
      while w < n:
        w += os.write(fd, buf[w:])
      off += n
      k += 1
    os.close(fd)
    os.close(os.open(_name(a.dir, s, a.rank, 'done'),
                     os.O_WRONLY | os.O_CREAT, 0o644))
  return 0


def _wait_marker(path, deadline):
  """Poll for the marker with open(); True once it exists."""
  while time.time() < deadline:
    try:
      os.close(os.open(path, os.O_RDONLY))
      return True
    except FileNotFoundError:
      time.sleep(0.05)
  return False


def _check(path, step, rank, size):
  """Read path back; return None when byte-exact, else a description."""
  try:
    fd = os.open(path, os.O_RDONLY)
  except OSError as e:
    return f'open errno={e.errno}'
  base = _base(step, rank)
  got, k, bad = 0, 0, None
  try:
    while got < size:
      want = _chunk(base, k, min(CHUNK, size - got))
      buf = b''
      while len(buf) < len(want):
        b = os.read(fd, len(want) - len(buf))
        if not b:
          break
        buf += b
      if buf != want and bad is None:
        bad = (f'chunk {k} differs' if len(buf) == len(want) else
               f'short read: got {got + len(buf)} of {size}')
      got += len(buf)
      if len(buf) < len(want):
        break
      k += 1
  finally:
    os.close(fd)
  return bad


def _read(a):
  """Read every file assigned to this consumer as soon as its marker shows."""
  mine = [(s, r) for s in range(a.steps) for r in range(a.ranks)
          if (s * a.ranks + r) % a.consumers == a.rank]
  bad = []
  deadline = time.time() + a.timeout
  for s, r in mine:
    if not _wait_marker(_name(a.dir, s, r, 'done'), deadline):
      bad.append([s, r, 'marker never appeared'])
      continue
    err = _check(_name(a.dir, s, r), s, r, a.size)
    if err:
      bad.append([s, r, err])
  print(json.dumps({'rank': a.rank, 'files': len(mine), 'bad': bad}))
  return 0


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('mode', choices=['write', 'read'])
  ap.add_argument('--dir', required=True)
  ap.add_argument('--rank', type=int, required=True)
  ap.add_argument('--ranks', type=int, default=1)
  ap.add_argument('--consumers', type=int, default=1)
  ap.add_argument('--steps', type=int, required=True)
  ap.add_argument('--size', type=int, required=True)
  ap.add_argument('--timeout', type=float, default=900)
  a = ap.parse_args()
  return _write(a) if a.mode == 'write' else _read(a)


if __name__ == '__main__':
  sys.exit(main())
