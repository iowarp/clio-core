"""Data coherence through one mount: growing files and O_DIRECT (#995, #1028).

Silent wrong data, not crashes: every call in these workloads succeeds, and
only a byte-for-byte check afterwards shows whether a region was lost or a
stale page was returned.

  grow_concurrent_writers   (#995) several writers extend one file at once,
                            each owning every W-th chunk; processes and
                            threads, 4 KiB .. 1 MiB + odd chunk sizes.
  odirect_pagecache_coherence (#1028) the four xfstests that flaked in CI,
                            re-implemented by the agent: generic/647 and
                            /729 (mmap-rw-fault), /209 (O_DIRECT writes
                            racing buffered readahead), /451 (O_DIRECT
                            rewrites with buffered readers).
  otrunc_while_open_for_write  an O_TRUNC open while another descriptor
                            holds buffered writes (shm_hash buffered them
                            past the truncate and kept the old size).
  xfstests_dio_family       (group 'coherence', opt-in) the real xfstests
                            binaries for those four, from the directory in
                            CLIO_SUITE_XFSTESTS (UNSUP when unset).

CLIO_SUITE_REPEAT=N repeats each workload N times inside one test (a
reproducer run; the default 1 is the regression guard).
"""

import os
import time

from suite import test, TestUnsupported

KiB = 1 << 10
MiB = 1 << 20


def _repeat():
  return max(1, int(os.environ.get('CLIO_SUITE_REPEAT', '1')))


# (writers, chunk, nchunks, procs): ~16-48 MiB files, aligned and odd chunks.
_GROW_CASES = [(4, 4 * KiB, 4096, True), (8, 64 * KiB, 512, True),
               (4, MiB, 48, True), (6, 12345, 2048, True),
               (8, 128 * KiB, 256, False), (4, MiB + 4097, 16, False)]


@test('grow_concurrent_writers', 'posix', max_nodes=1, timeout=3600)
def t_grow_concurrent_writers(ctx):
  """#995: concurrent writers extending one file lose no region."""
  ctx.ok(0, 'makedirs', path=ctx.p())
  fails = []
  runs = 0
  for r in range(_repeat()):
    for k, (w, chunk, n, procs) in enumerate(_GROW_CASES):
      path = ctx.p(f'g{r}_{k}')
      res = ctx.ok(0, 'grow_writers', timeout=900, path=path, writers=w,
                   chunk=chunk, nchunks=n, seed=1000 * r + k, procs=procs)
      runs += 1
      if res['bad']:
        fails.append({'round': r, 'writers': w, 'chunk': chunk,
                      'procs': procs, 'bad': res['bad'][:3]})
      ctx.ok(0, 'unlink', path=path)
  ctx.metrics.update({'runs': runs, 'failed_runs': len(fails)})
  ctx.check(not fails, f'{len(fails)}/{runs} growing files lost data: '
                       f'{fails[:2]}')


@test('odirect_pagecache_coherence', 'posix', max_nodes=1, timeout=3600)
def t_odirect_pagecache_coherence(ctx):
  """#1028: O_DIRECT stays coherent with the page cache and mmap."""
  ctx.ok(0, 'makedirs', path=ctx.p())
  fails = {}
  counts = {}

  def run(name, op, **args):
    res = ctx.ok(0, op, timeout=600, **args)
    counts[name] = counts.get(name, 0) + 1
    if res['bad']:
      fails.setdefault(name, []).append(res['bad'][:3])

  for r in range(_repeat()):
    for k in range(10):
      run('generic/647', 'mmap_rw_fault', path=ctx.p(f'mrf{r}_{k}'))
      run('generic/729', 'mmap_rw_fault', path=ctx.p(f'mrf2{r}_{k}'),
          opt2=True)
    run('generic/209', 'dio_vs_readahead', path=ctx.p(f'dra{r}'), secs=8,
        seed=r)
    run('generic/451', 'cycle_write', path=ctx.p(f'cw{r}'), secs=8)
  ctx.metrics.update({'runs': counts,
                      'failed': {k: len(v) for k, v in fails.items()}})
  ctx.check(not fails, f'stale or wrong data: '
                       f'{ {k: v[:1] for k, v in fails.items()} }')


_XFS_PROGS = [
    ('generic/647', 'src/mmap-rw-fault {f}'),
    ('generic/729', 'src/mmap-rw-fault -2 {f}'),
    ('generic/209', 'src/aio-dio-regress/aio-dio-invalidate-readahead {f}'),
    ('generic/451', 'timeout -s TERM 30s src/aio-dio-regress/'
                    'aio-dio-cycle-write -c 999999 -b 655360 {f}; '
                    'r=$?; [ $r -eq 124 ] && r=0; exit $r'),
]


@test('xfstests_dio_family', 'coherence', max_nodes=1, timeout=7200)
def t_xfstests_dio_family(ctx):
  """#1028: the real xfstests binaries for generic/209, 451, 647, 729."""
  xfs = os.environ.get('CLIO_SUITE_XFSTESTS', '')
  if not xfs or not os.path.isdir(os.path.join(xfs, 'src')):
    raise TestUnsupported('CLIO_SUITE_XFSTESTS (a built xfstests tree) unset')
  ctx.ok(0, 'makedirs', path=ctx.p())
  fails = {}
  counts = {}
  secs = {}
  outs = {}
  for r in range(_repeat()):
    for name, cmd in _XFS_PROGS:
      f = ctx.p(f'x{r}_{name.split("/")[1]}')
      rd = ''
      if name == 'generic/451':  # buffered readers, as the test runs them
        rd = (f'touch {f} {f}.go; for i in 1 2 3 4; do '
              f'(end=$((SECONDS+30)); '
              f'while [ $SECONDS -lt $end ] && [ -e {f}.go ]; do '
              f'dd if={f} of=/dev/null bs=640k 2>/dev/null; done) & done; ')
      sh = (f'cd {xfs} && {rd}( {cmd.format(f=f)} ); rc=$?; rm -f {f}.go; '
            f'wait; rm -f {f}; exit $rc')
      t0 = time.monotonic()
      res = ctx.ok(0, 'sh', timeout=300, cmd=sh)
      counts[name] = counts.get(name, 0) + 1
      secs.setdefault(name, []).append(round(time.monotonic() - t0, 1))
      text = res['out'] + res['err']
      outs[name] = text[:300]
      # xfstests judges these by their output: silence (209: its one
      # 'without error' line). aio-dio-cycle-write exits 0 after printing
      # stale data.
      quiet = text.strip() in ('', 'test ran for 30 seconds without error')
      if res['rc'] != 0 or not quiet:
        fails.setdefault(name, []).append((res['rc'], text[:300]))
  ctx.metrics.update({'runs': counts, 'secs': secs, 'last_output': outs,
                      'failed': {k: len(v) for k, v in fails.items()}})
  ctx.check(not fails, f'xfstests failures: '
                       f'{ {k: v[:2] for k, v in fails.items()} }')


@test('otrunc_while_open_for_write', 'posix', max_nodes=1)
def t_otrunc_while_open_for_write(ctx):
  """O_TRUNC open of a file another descriptor just wrote leaves it empty.

  The first descriptor stays open across the truncate, so a data path that
  buffers its writes (shm_hash) still holds them when the O_TRUNC open
  arrives; they must not land after the cut or keep the old size."""
  ctx.ok(0, 'makedirs', path=ctx.p())
  bad = []
  for r in range(_repeat()):
    p = ctx.p(f'f{r}')
    h1 = ctx.ok(0, 'open', path=p, flags='rwc')
    ctx.ok(0, 'fpwrite', h=h1, off=0, length=3 * MiB + 17, seed=r)
    h2 = ctx.ok(0, 'open', path=p, flags='wt')
    sz = [ctx.ok(0, 'fstat', h=h2)['size'], ctx.ok(0, 'stat', path=p)['size']]
    ctx.ok(0, 'close', h=h2)
    ctx.ok(0, 'close', h=h1)
    sz.append(ctx.ok(0, 'stat', path=p)['size'])
    sz.append(len(ctx.ok(0, 'read_hex', path=p)) // 2)
    if any(sz):
      bad.append({'round': r, 'sizes': sz})
    ctx.ok(0, 'unlink', path=p)
  ctx.check(not bad, f'bytes survived O_TRUNC: {bad[:3]}')
