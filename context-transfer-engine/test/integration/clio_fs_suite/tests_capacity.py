"""Capacity: what a full clio-fs looks like to applications.

Not in the default groups: filling the cluster takes a long time on a
normally sized deployment. Run it on a small one, e.g.

  suite.py --groups capacity --disk-gb 2 ...

A full filesystem must behave like ext4's: the write (or the close/fsync that
reports it) fails with ENOSPC -- never EIO, which tells an application its
data or device is broken -- every byte acknowledged before that stays intact,
and deleting files makes room again.
"""

import time

from suite import test
from tests_fault import restart_cluster

MiB = 1 << 20
FILE_SIZE = 256 * MiB
MAX_FILES = 400  # 100 GiB: past any sensible --disk-gb for this group


@test('capacity_full_is_enospc', 'capacity', min_nodes=1, redeploy_after=True,
      timeout=7200)
def t_full_is_enospc(ctx):
  """Fill the cluster from node0, 256 MiB at a time, until a write fails.
  The failure is ENOSPC; every complete file verifies; after deleting them
  a new file can be written and read back."""
  written = []
  err = None
  for k in range(MAX_FILES):
    path = ctx.p(f'fill{k}')
    r = ctx.call(0, 'write_file', path=path, size=FILE_SIZE, seed=k,
                 fsync=True, timeout=900)
    if not r['ok']:
      err = r.get('err', '')
      break
    written.append((path, k))
  ctx.metrics['files_before_full'] = len(written)
  ctx.metrics['bytes_before_full_mib'] = len(written) * FILE_SIZE // MiB
  ctx.check(err is not None,
            f'wrote {len(written)} x 256 MiB without the cluster filling; '
            f'rerun with a smaller --disk-gb')
  ctx.metrics['full_error'] = (err or '')[:120]
  ctx.check(err is not None and err.startswith('ENOSPC'),
            f'a full cluster failed the write with {err!r}, not ENOSPC')
  bad = []
  for path, k in written:
    v = ctx.call(0, 'verify_file', path=path, size=FILE_SIZE, seed=k,
                 timeout=900)
    if not v['ok'] or not v['ret']['size_ok'] or v['ret']['mismatch']:
      bad.append((path, v.get('err') or v.get('ret')))
  ctx.check(not bad, f'{len(bad)} files acknowledged before the cluster '
                     f'filled are damaged, e.g. {bad[:3]}')
  # Metadata on a full store: creating files and a directory must finish,
  # each one succeeding or failing ENOSPC. (Inode records that could not be
  # stored used to be retried forever, so every create and close hung.)
  t0 = time.time()
  md = ctx.call(0, 'mkdir', path=ctx.p('meta_when_full'), timeout=120)
  ctx.check(not md.get('hang') and not md.get('agent_dead'),
            'mkdir on the full cluster hung')
  md_err = '' if md['ok'] else (md.get('err') or '')
  ctx.metrics['mkdir_when_full'] = md_err.split(':', 1)[0] or 'ok'
  ctx.check(md['ok'] or md_err.startswith('ENOSPC'),
            f'mkdir on a full cluster failed with {md_err!r}, not ENOSPC')
  # A refused mkdir leaves no directory: create in the test's own instead
  # (every create in a missing directory is ENOENT, which says nothing).
  meta_dir = ctx.p('meta_when_full') if md['ok'] else ctx.dir
  r = ctx.call(0, 'create_many', dirpath=meta_dir, prefix='m',
               count=200, timeout=120)
  ctx.metrics['meta_when_full_s'] = round(time.time() - t0, 1)
  ctx.check(not r.get('hang') and not r.get('agent_dead'),
            'creating files on the full cluster hung')
  if r['ok']:
    # The agent reports 'ENOSPC: <message>'; compare the errno name only.
    errs = {e.split(':', 1)[0] for _, e in r['ret']['fails']}
    ctx.metrics['meta_when_full'] = {'created': r['ret']['created'],
                                     'errors': sorted(errs)}
    ctx.check(errs <= {'ENOSPC'},
              f'creates on a full cluster failed with {sorted(errs)}, '
              f'not ENOSPC')
  ctx.call(0, 'unlink', path=ctx.p(f'fill{len(written)}'))  # the partial one
  for path, _ in written:
    ctx.ok(0, 'unlink', path=path, timeout=300)
  # Room again: space freed by unlink is reusable (purges may lag a little).
  again = ctx.p('after_free')
  ok = False
  for _ in range(30):
    r = ctx.call(0, 'write_file', path=again, size=FILE_SIZE, seed=999,
                 fsync=True, timeout=900)
    if r['ok']:
      ok = True
      break
    time.sleep(10)
  ctx.check(ok, 'after deleting every file the cluster still refuses a '
                '256 MiB write')
  if ok:
    v = ctx.ok(0, 'verify_file', path=again, size=FILE_SIZE, seed=999,
               timeout=900)
    ctx.check(v['size_ok'] and not v['mismatch'],
              f'the file written after freeing space reads back wrong: {v}')


@test('capacity_writeback_full_is_enospc', 'capacity', min_nodes=1,
      redeploy_after=True, timeout=7200)
def t_writeback_full_is_enospc(ctx):
  """The same, the way ordinary programs write: no fsync, so the bytes go
  through the batched write-behind path and a full store surfaces at write
  or close. That failure, a mkdir and a create on the full filesystem all
  fail ENOSPC -- never EIO -- and deleting files makes room again."""
  written, err = [], None
  # Twice everything the cluster can hold (every node's RAM and disk tier):
  # buffered writes acknowledged past that are bytes that cannot have been
  # stored. The write-back cache used to accept them all -- its flushes
  # failed no-space and the bytes were dropped behind a sticky error only
  # fsync reports (#1447) -- which read as "never filled" and hid the bug.
  cl = ctx.cl
  cap_gib = (getattr(cl, 'ram_gb', 0) + getattr(cl, 'disk_gb', 0)) * \
      len(ctx.hosts)
  limit = min(MAX_FILES, (2 * cap_gib * 1024 * MiB) // FILE_SIZE + 4)
  for k in range(limit):
    path = ctx.p(f'wb{k}')
    r = ctx.call(0, 'write_file', path=path, size=FILE_SIZE, seed=k,
                 timeout=900)
    if not r['ok']:
      err = r.get('err', '')
      break
    written.append(path)
  ctx.metrics['files_before_full'] = len(written)
  ctx.metrics['capacity_gib'] = cap_gib
  ctx.check(err is not None or limit == MAX_FILES,
            f'{len(written) * FILE_SIZE // MiB // 1024} GiB of buffered '
            f'writes acknowledged on a cluster that holds {cap_gib} GiB: '
            f'bytes that cannot be stored were reported written')
  ctx.check(err is not None, 'the cluster never filled; use a smaller '
                             '--disk-gb')
  ctx.metrics['full_error'] = (err or '')[:120]
  ctx.check(err is not None and err.startswith('ENOSPC'),
            f'a full cluster failed a buffered write with {err!r}, not ENOSPC')
  # Metadata on a full filesystem: success (there was room) or ENOSPC.
  for op, args in (('mkdir', {'path': ctx.p('full_dir')}),
                   ('write_file', {'path': ctx.p('full_small'), 'size': 4096,
                                   'seed': 1})):
    r = ctx.call(0, op, **args)
    e = r.get('err') or ''
    ctx.check(r['ok'] or e.startswith('ENOSPC'),
              f'{op} on a full filesystem failed with {e!r}, not ENOSPC')
  for p in [ctx.p(f'wb{len(written)}'), ctx.p('full_small')]:
    ctx.call(0, 'unlink', path=p)
  for p in written:
    ctx.ok(0, 'unlink', path=p, timeout=300)
  ok = False
  for _ in range(30):
    if ctx.call(0, 'write_file', path=ctx.p('wb_again'), size=FILE_SIZE,
                seed=999, timeout=900)['ok']:
      ok = True
      break
    time.sleep(10)
  ctx.check(ok, 'after deleting every file a 256 MiB write still fails')


@test('capacity_close_reports_lost_writes', 'capacity', min_nodes=1,
      redeploy_after=True, timeout=7200)
def t_close_reports_lost_writes(ctx):
  """Acknowledged writes the store cannot hold are never lost silently.
  Files are written past the cluster's capacity without fsync, all fds held
  open; then room is made (so a no-space state the cache latched is cleared
  by a later write) and every fd is closed, half after an fsync. For each
  file: either all of its acknowledged bytes read back, or its close -- and
  its fsync, if it had one -- failed (ENOSPC, or EIO). close flushes fully
  (#1447: buffered bytes whose flush failed used to vanish with close and
  fsync both returning 0)."""
  cl = ctx.cl
  cap_gib = (getattr(cl, 'ram_gb', 0) + getattr(cl, 'disk_gb', 0)) * \
      len(ctx.hosts)
  # Some room to free later: fsync'd files, a tenth of the capacity.
  spare = []
  for k in range(max(1, cap_gib * 1024 * MiB // 10 // FILE_SIZE)):
    p = ctx.p(f'spare{k}')
    if not ctx.call(0, 'write_file', path=p, size=FILE_SIZE, seed=500 + k,
                    fsync=True, timeout=900)['ok']:
      break
    spare.append(p)
  n = min(MAX_FILES, (2 * cap_gib * 1024 * MiB) // FILE_SIZE + 2)
  paths = [ctx.p(f'held{k}') for k in range(n)]
  w = ctx.call(0, 'write_open_files', paths=paths, size=FILE_SIZE, seed=700,
               timeout=7000)
  ctx.check(w['ok'], f'writing the held files failed: {w.get("err")}')
  wrote = w['ret']['files']
  ctx.metrics['held_files'] = len(wrote)
  ctx.metrics['held_write_errors'] = sum(1 for f in wrote if f['write_err'])
  ctx.metrics['acked_gib'] = round(sum(f['acked'] for f in wrote) / 2**30, 1)
  refused = [f for f in wrote if f.get('open_failed')]
  ctx.metrics['creates_refused'] = len(refused)
  ctx.check(len(refused) < len(wrote), 'no file could be created at all')
  bad = [f['write_err'] for f in refused
         if not f['write_err'].startswith('ENOSPC')]
  ctx.check(not bad, f'creates failed with other than ENOSPC: {bad[:4]}')
  # Make room, and land one write so a latched full state is cleared.
  for p in spare:
    ctx.call(0, 'unlink', path=p, timeout=300)
  time.sleep(5)
  ctx.call(0, 'write_file', path=ctx.p('after_room'), size=4096, seed=1,
           fsync=True)
  r = ctx.call(0, 'finish_open_files', fsync_every=2, timeout=7000)
  ctx.check(r['ok'], f'closing the held files failed: {r.get("err")}')
  fin = r['ret']['files']
  errs = {(f['close_err'] or '').split(':', 1)[0] for f in fin} | \
      {(f['fsync_err'] or '').split(':', 1)[0] for f in fin}
  errs.discard('')
  silent = [f['path'].rsplit('/', 1)[-1] for f in fin
            if not f['intact'] and not f['close_err']]
  fsync_only = [f['path'].rsplit('/', 1)[-1] for f in fin
                if f['fsync_err'] and not f['close_err']]
  ctx.metrics['close_errors'] = sum(1 for f in fin if f['close_err'])
  ctx.metrics['fsync_errors'] = sum(1 for f in fin if f['fsync_err'])
  ctx.metrics['lost_reported'] = sum(1 for f in fin if not f['intact'])
  ctx.metrics['errnos'] = sorted(errs)
  ctx.check(not silent, f'{len(silent)} files lost acknowledged bytes while '
                        f'their close returned 0, e.g. {silent[:4]}')
  ctx.check(not fsync_only, f'{len(fsync_only)} files whose fsync failed '
                            f'closed without error, e.g. {fsync_only[:4]}')
  ctx.check(errs <= {'ENOSPC', 'EIO'}, f'unexpected errors {sorted(errs)}')
  for f in fin:
    ctx.call(0, 'unlink', path=f['path'], timeout=300)
  ctx.call(0, 'unlink', path=ctx.p('after_room'))


def _errno_name(r):
  """The errno name of a failed agent call ('' for success)."""
  return '' if r['ok'] else (r.get('err') or '').split(':', 1)[0]


@test('capacity_full_metadata_durable', 'capacity', min_nodes=1,
      redeploy_after=True, timeout=7200)
def t_full_metadata_durable(ctx):
  """On a full persistent store, metadata operations either fail (ENOSPC)
  or are durable: a setxattr + fsync, a mkdir and a create + fsync that
  report success all survive every daemon being SIGKILLed and restarted
  (#1622). Metadata used to fall back to RAM when no persistent tier
  accepted it, reporting success that a restart lost."""
  keep = ctx.p('keep')
  ctx.ok(0, 'write_file', path=keep, size=4096, seed=1, fsync=True)
  # Fill to the last few KiB: 256 MiB files until one fails, then smaller
  # ones, so no persistent tier has room left even for a metadata blob. A
  # file whose write failed is removed (its bytes would only hold RAM).
  written, err = [], None
  for size in (FILE_SIZE, 16 * MiB, MiB, 64 << 10, 4 << 10):
    for k in range(MAX_FILES):
      path = ctx.p(f'fill{size}_{k}')
      r = ctx.call(0, 'write_file', path=path, size=size, seed=k,
                   fsync=True, timeout=900)
      if not r['ok']:
        err = r.get('err', '')
        ctx.call(0, 'unlink', path=path)
        break
      written.append(path)
  ctx.metrics['files_before_full'] = len(written)
  ctx.check(err is not None, 'the cluster never filled; use a smaller '
                             '--disk-gb')
  # Each operation: (name, its result, how to check it after the restart).
  ops = []
  value = 'c0ffee' * 8
  xa = ctx.call(0, 'setxattr', path=keep, name='user.full', value_hex=value)
  if xa['ok']:
    h = ctx.call(0, 'open', path=keep, flags='r+')
    if h['ok']:
      xa = ctx.call(0, 'fsync', h=h['ret'])
      ctx.call(0, 'close', h=h['ret'])
    else:
      xa = h
  ops.append(('setxattr+fsync', xa))
  md = ctx.call(0, 'mkdir', path=ctx.p('dir_when_full'))
  ops.append(('mkdir', md))
  nf = ctx.call(0, 'write_file', path=ctx.p('new_when_full'), size=4096,
                seed=7, fsync=True)
  ops.append(('create+fsync', nf))
  ctx.metrics['ops_when_full'] = {n: _errno_name(r) or 'ok' for n, r in ops}
  bad = {n: _errno_name(r) for n, r in ops
         if not r['ok'] and _errno_name(r) != 'ENOSPC'}
  ctx.check(not bad, f'metadata operations on a full store failed with '
                     f'{bad}, not ENOSPC')
  restart_cluster(ctx, crash=True)
  lost = []
  if xa['ok']:
    g = ctx.call(0, 'getxattr', path=keep, name='user.full')
    if not g['ok'] or g['ret'] != value:
      lost.append(f'xattr: {g.get("err") or g.get("ret")}')
  if md['ok'] and not ctx.call(0, 'exists', path=ctx.p('dir_when_full'))['ret']:
    lost.append('directory')
  if nf['ok']:
    v = ctx.call(0, 'verify_file', path=ctx.p('new_when_full'), size=4096,
                 seed=7)
    if not v['ok'] or not v['ret']['size_ok'] or v['ret']['mismatch']:
      lost.append(f'file: {v.get("err") or v.get("ret")}')
  ctx.check(not lost, f'metadata acknowledged on a full store was lost by '
                      f'a restart: {lost}')
