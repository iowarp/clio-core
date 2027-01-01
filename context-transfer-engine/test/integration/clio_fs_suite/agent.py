#!/usr/bin/env python3
"""Per-node POSIX operation agent for the clio-fs scale/reliability suite.

The orchestrator (suite.py) starts one agent per node over ssh and drives it
with newline-delimited JSON requests on stdin; each request gets exactly one
JSON reply on stdout.  Keeping a live agent per node (instead of one ssh per
operation) lets a test hold a file descriptor open on node A while node B
unlinks / renames / rewrites the file, which is where distributed filesystem
bugs live.

Every operation runs on a worker thread with a deadline.  A filesystem call
that does not return inside the deadline is reported as a HANG rather than
blocking the agent: that is the failure mode that matters most for a FUSE
filesystem (a stuck request parks the caller in uninterruptible sleep, and
on a batch cluster an unkillable process drains the node).  The agent can
abort the FUSE connection behind a mount (``abort_mount``) so the stuck
callers return ENOTCONN and the node stays healthy.

Request:  {"id": 1, "op": "write_file", "args": {...}, "timeout": 60}
Reply:    {"id": 1, "ok": true, "ret": ..., "ms": 1.2}
          {"id": 1, "ok": false, "errno": 2, "err": "ENOENT ...", "ms": ..}
          {"id": 1, "ok": false, "hang": true, "ms": ...}
"""

import ctypes
import errno as errno_mod
import fcntl
import hashlib
import json
import os
import random
import shutil
import stat as stat_mod
import subprocess
import sys
import threading
import time

import coherence
import stress_records as sr


def _install_fsync_on_close():
  """Fsync every written file descriptor before it is closed.

  Set up when CLIO_SUITE_FSYNC_ON_CLOSE=1 (the suite runs a write-back
  cache): written data is only guaranteed visible on other nodes after an
  fsync, so the agent closes the files it wrote the way a correct workload
  does. Only descriptors that were written, truncated or mapped are synced
  (an fsync asks every node), and every write path in this process (the
  ops here, stress_records, fsx) goes through these os functions.
  """
  written = set()
  real_close = os.close

  def mark(fn):
    def wrapper(fd, *a, **kw):
      r = fn(fd, *a, **kw)
      written.add(fd)
      return r
    return wrapper

  for name in ('write', 'pwrite', 'writev', 'pwritev', 'ftruncate',
               'posix_fallocate'):
    if hasattr(os, name):
      setattr(os, name, mark(getattr(os, name)))

  import mmap as mmap_mod
  real_mmap = mmap_mod.mmap

  class _Mmap(real_mmap):
    """mmap.mmap that marks a shared writable mapping's file written."""
    def __new__(cls, fileno, *a, **kw):
      if fileno >= 0:
        written.add(fileno)
      return real_mmap.__new__(cls, fileno, *a, **kw)

  mmap_mod.mmap = _Mmap

  def close(fd):
    if fd in written:
      written.discard(fd)
      try:
        os.fsync(fd)
      except OSError:
        pass  # the close (and the test's own checks) report real errors
    real_close(fd)

  os.close = close


_plain_close = os.close  # what a program calls: no fsync before it

if os.environ.get('CLIO_SUITE_FSYNC_ON_CLOSE') == '1':
  _install_fsync_on_close()

BLOCK = 65536  # Granularity of the deterministic data pattern.

_libc = ctypes.CDLL(None, use_errno=True)
_SYS_RENAMEAT2 = 316  # x86_64
_AT_FDCWD = -100
RENAME_NOREPLACE = 1
RENAME_EXCHANGE = 2
FALLOC_FL_KEEP_SIZE = 1
FALLOC_FL_PUNCH_HOLE = 2


# ---------------------------------------------------------------------------
# Deterministic data pattern.  Content of a file written with seed S is the
# concatenation of pattern blocks P(S, 0), P(S, 1), ...  Any node can then
# regenerate and verify any byte range without the data crossing the wire.
# ---------------------------------------------------------------------------
_pat_cache = {}


def pattern_block(seed, idx):
  """Return the idx-th BLOCK-sized pattern block for the given seed."""
  key = (seed, idx)
  blk = _pat_cache.get(key)
  if blk is None:
    blk = random.Random(f'{seed}:{idx}').randbytes(BLOCK)
    if len(_pat_cache) > 4096:
      _pat_cache.clear()
    _pat_cache[key] = blk
  return blk


def pattern(seed, off, length):
  """Return pattern bytes [off, off+length) for seed."""
  out = bytearray()
  pos = off
  end = off + length
  while pos < end:
    idx = pos // BLOCK
    boff = pos % BLOCK
    take = min(BLOCK - boff, end - pos)
    out += pattern_block(seed, idx)[boff:boff + take]
    pos += take
  return bytes(out)


def _err(e):
  """Convert an OSError into a reply fragment."""
  code = getattr(e, 'errno', None)
  name = errno_mod.errorcode.get(code, str(code)) if code else type(e).__name__
  return {'ok': False, 'errno': code, 'err': f'{name}: {e}'}


def _st(s):
  """Serialize an os.stat_result."""
  return {'mode': s.st_mode, 'ino': s.st_ino, 'nlink': s.st_nlink,
          'uid': s.st_uid, 'gid': s.st_gid, 'size': s.st_size,
          'blocks': s.st_blocks, 'atime_ns': s.st_atime_ns,
          'mtime_ns': s.st_mtime_ns, 'ctime_ns': s.st_ctime_ns,
          'isdir': stat_mod.S_ISDIR(s.st_mode),
          'isreg': stat_mod.S_ISREG(s.st_mode),
          'islnk': stat_mod.S_ISLNK(s.st_mode),
          'perm': stat_mod.S_IMODE(s.st_mode)}


class Agent:
  """Executes filesystem operations; holds open descriptors by handle."""

  def __init__(self):
    self.fds = {}
    self.next_h = 1

  # -- descriptor management --------------------------------------------
  def op_open(self, path, flags='r', mode=0o644):
    """Open path and return a handle; flags is a string of r/w/c/x/t/a/d."""
    fl = 0
    if 'w' in flags and 'r' in flags:
      fl |= os.O_RDWR
    elif 'w' in flags:
      fl |= os.O_WRONLY
    else:
      fl |= os.O_RDONLY
    if 'c' in flags:
      fl |= os.O_CREAT
    if 'x' in flags:
      fl |= os.O_EXCL
    if 't' in flags:
      fl |= os.O_TRUNC
    if 'a' in flags:
      fl |= os.O_APPEND
    if 'd' in flags:
      fl |= os.O_DIRECTORY
    if 's' in flags:
      fl |= os.O_SYNC
    fd = os.open(path, fl, mode)
    h = self.next_h
    self.next_h += 1
    self.fds[h] = fd
    return h

  def op_close(self, h, plain=False):
    """Close handle h; plain: without the fsync of _install_fsync_on_close."""
    (_plain_close if plain else os.close)(self.fds.pop(h))
    return True

  def op_fpwrite(self, h, off, length, seed):
    """pwrite pattern(seed, off, length) at off on handle h."""
    data = pattern(seed, off, length)
    return os.pwrite(self.fds[h], data, off)

  def op_fwrite(self, h, data_hex=None, length=0, seed=0, off=0):
    """write() (not pwrite) either literal hex data or pattern bytes."""
    data = bytes.fromhex(data_hex) if data_hex is not None else \
        pattern(seed, off, length)
    return os.write(self.fds[h], data)

  def op_fpread_verify(self, h, off, length, seed):
    """pread [off,off+len) and compare with the pattern; return mismatch."""
    got = sr._pread_full(self.fds[h], length, off)
    return _compare(got, pattern(seed, off, length), off)

  def op_forget_pages(self, h):
    """Drop the open file's clean pages from the kernel's page cache, so
    that the next read reaches the filesystem."""
    os.posix_fadvise(self.fds[h], 0, 0, os.POSIX_FADV_DONTNEED)
    return True

  def op_fpread_hex(self, h, off, length, uncached=False):
    """pread; `uncached`: not from this node's kernel (its clean pages go)."""
    if uncached:
      os.posix_fadvise(self.fds[h], 0, 0, os.POSIX_FADV_DONTNEED)
    return sr._pread_full(self.fds[h], length, off).hex()

  def op_fstat(self, h):
    return _st(os.fstat(self.fds[h]))

  def op_fsync(self, h):
    os.fsync(self.fds[h])
    return True

  def op_push_dirty(self, h):
    """Write handle h's dirty page-cache pages out to the filesystem and
    wait for them (sync_file_range WAIT_BEFORE|WRITE|WAIT_AFTER), without
    an fsync: under a FUSE writeback cache the bytes reach the daemon as
    plain writes, so the file's unsynced window opens now, not at the next
    fsync."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.sync_file_range.argtypes = [ctypes.c_int, ctypes.c_int64,
                                     ctypes.c_int64, ctypes.c_uint]
    if libc.sync_file_range(self.fds[h], 0, 0, 7) != 0:
      e = ctypes.get_errno()
      raise OSError(e, os.strerror(e))
    return True

  def op_fdatasync(self, h):
    os.fdatasync(self.fds[h])
    return True

  def op_ftruncate(self, h, size):
    os.ftruncate(self.fds[h], size)
    return True

  def op_lseek(self, h, off, whence):
    return os.lseek(self.fds[h], off, {'set': 0, 'cur': 1, 'end': 2,
                                       'data': 3, 'hole': 4}[whence])

  def op_flock(self, h, kind):
    """kind: ex, sh, un, ex_nb, sh_nb."""
    m = {'ex': fcntl.LOCK_EX, 'sh': fcntl.LOCK_SH, 'un': fcntl.LOCK_UN,
         'ex_nb': fcntl.LOCK_EX | fcntl.LOCK_NB,
         'sh_nb': fcntl.LOCK_SH | fcntl.LOCK_NB}[kind]
    fcntl.flock(self.fds[h], m)
    return True

  def op_lockf(self, h, kind, off=0, length=0):
    m = {'ex': fcntl.LOCK_EX, 'un': fcntl.LOCK_UN,
         'ex_nb': fcntl.LOCK_EX | fcntl.LOCK_NB}[kind]
    fcntl.lockf(self.fds[h], m, length, off)
    return True

  def op_fallocate(self, h, off, length, flags=0):
    fd = self.fds[h]
    if flags == 0:
      os.posix_fallocate(fd, off, length)
      return True
    r = _libc.fallocate(ctypes.c_int(fd), ctypes.c_int(flags),
                        ctypes.c_long(off), ctypes.c_long(length))
    if r != 0:
      e = ctypes.get_errno()
      raise OSError(e, os.strerror(e))
    return True

  def op_mmap_rw(self, h, off, length, seed):
    """Write pattern through a shared mapping, msync, then read back."""
    import mmap
    fd = self.fds[h]
    mm = mmap.mmap(fd, off + length, mmap.MAP_SHARED,
                   mmap.PROT_READ | mmap.PROT_WRITE)
    data = pattern(seed, off, length)
    mm[off:off + length] = data
    mm.flush()
    back = bytes(mm[off:off + length])
    mm.close()
    return _compare(back, data, off)

  def op_close_all(self):
    n = 0
    for h in list(self.fds):
      try:
        os.close(self.fds.pop(h))
        n += 1
      except OSError:
        pass
    return n

  # -- whole-file helpers ------------------------------------------------
  def op_write_file(self, path, size, seed, chunk=1 << 20, fsync=False,
                    flags='wct', mode=0o644):
    """Create/overwrite path with pattern(seed); return sha256 of content."""
    fl = os.O_WRONLY
    if 'c' in flags:
      fl |= os.O_CREAT
    if 't' in flags:
      fl |= os.O_TRUNC
    if 'x' in flags:
      fl |= os.O_EXCL
    fd = os.open(path, fl, mode)
    h = hashlib.sha256()
    try:
      off = 0
      while off < size:
        n = min(chunk, size - off)
        d = pattern(seed, off, n)
        # A short count is legal (a write split into several requests, the
        # store filling after the first): write the rest, as applications
        # do; the call that cannot make progress raises the real errno.
        w = 0
        while w < n:
          k = os.write(fd, d[w:])
          if k <= 0:
            raise OSError(errno_mod.EIO, f'write made no progress at '
                                         f'{off + w}')
          w += k
        h.update(d)
        off += n
      if fsync:
        os.fsync(fd)
    finally:
      os.close(fd)
    return h.hexdigest()

  def op_append_records(self, path, writer, count, reclen=64, start=0,
                        close=True, max_secs=0.0, fsync_every=0,
                        times=False):
    """O_APPEND `count` self-identifying records (W<writer>R<seq>, padded to
    reclen bytes incl. the newline) with one write(2) each. Stops early after
    max_secs (0 = never). Returns the acknowledged seqs as [first, last]
    runs, the failed writes, and the close() result; with times, also the
    wall time each acknowledged write returned (by position, None if not
    acknowledged)."""
    fd = os.open(path, os.O_WRONLY | os.O_APPEND)
    acked, fails, t0 = [], [], time.time()
    synced = []  # [last seq covered, wall time] per successful fsync
    fsync_fails = []  # [last seq covered, error] per failed fsync
    max_write_s = [-1, 0.0, 0.0]  # slowest write: [seq, seconds, start time]
    done_at = []
    try:
      for k in range(start, start + count):
        if max_secs and time.time() - t0 > max_secs:
          break
        rec = f'W{writer:03d}R{k:07d}'.ljust(reclen - 1, '.') + '\n'
        tw = time.time()
        try:
          if os.write(fd, rec.encode()) == reclen:
            if acked and acked[-1][1] == k - 1:
              acked[-1][1] = k
            else:
              acked.append([k, k])
          else:
            fails.append([k, 'short'])
        except OSError as e:
          # [seq, error, wall time the write started, seconds it took]
          fails.append([k, _err(e)['err'], tw, round(time.time() - tw, 3)])
          if len(fails) > 200:
            break
        slow = time.time() - tw
        if times:
          ok = bool(acked) and acked[-1][1] == k
          done_at.append(round(tw + slow, 4) if ok else None)
        if slow > max_write_s[1]:
          max_write_s[:] = [k, slow, tw]
        if fsync_every and (k + 1) % fsync_every == 0:
          try:
            os.fsync(fd)
            synced.append([k, time.time()])
          except OSError as e:
            fsync_fails.append([k, _err(e)['err']])
    finally:
      close_err = None
      if close:
        try:
          os.close(fd)
        except OSError as e:
          close_err = _err(e)['err']
    return {'acked': acked, 'fails': fails[:20], 'nfail': len(fails),
            'close_err': close_err, 'synced': synced,
            'fsync_fails': fsync_fails[:50], 'max_write_s': max_write_s,
            't0': t0, 't_end': time.time(), 'done_at': done_at}

  def op_scan_records(self, path, reclen=64):
    """Parse a file of append_records records. Returns the byte size, each
    writer's seqs in file order, and the offsets of unparseable records."""
    with open(path, 'rb') as f:
      data = f.read()
    by_writer, bad, bad_sample, nonzero_bad = {}, [], '', 0
    for off in range(0, len(data) - len(data) % reclen, reclen):
      rec = data[off:off + reclen]
      try:
        txt = rec.decode()
        w, k = int(txt[1:4]), int(txt[5:12])
        ok = (txt[0] == 'W' and txt[4] == 'R' and txt.endswith('\n') and
              txt == f'W{w:03d}R{k:07d}'.ljust(reclen - 1, '.') + '\n')
      except (UnicodeDecodeError, ValueError):
        ok = False
      if not ok:
        if rec != bytes(reclen):
          nonzero_bad += 1
        if not bad:
          bad_sample = rec.hex()
        if len(bad) < 20:
          bad.append(off)
        continue
      by_writer.setdefault(str(w), []).append(k)
    zero_runs, start = [], None
    for off in range(0, len(data) - len(data) % reclen, reclen):
      z = data[off:off + reclen] == bytes(reclen)
      if z and start is None:
        start = off
      if not z and start is not None:
        zero_runs.append([start, off])
        start = None
    if start is not None:
      zero_runs.append([start, len(data)])
    return {'size': len(data), 'by_writer': by_writer, 'bad': bad,
            'tail': len(data) % reclen, 'bad_sample': bad_sample,
            'zero_runs': zero_runs[:10], 'nonzero_bad': nonzero_bad}

  def op_write_open_files(self, paths, size, seed, chunk=1 << 20):
    """Write `size` bytes to each path WITHOUT fsync and keep every fd open
    (for op_finish_open_files). A write that fails stops that file; its
    acknowledged bytes are recorded. A file that cannot be created is listed
    with `open_failed` and holds no fd."""
    files = []
    for k, p in enumerate(paths):
      try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
      except OSError as e:
        # A full store may refuse the new file itself: nothing to hold.
        files.append({'path': p, 'acked': 0, 'write_err': _err(e)['err'],
                      'open_failed': True})
        continue
      acked, werr = 0, None
      while acked < size:
        n = min(chunk, size - acked)
        try:
          w = os.write(fd, pattern(seed + k, acked, n))
        except OSError as e:
          werr = _err(e)['err']
          break
        if w <= 0:
          werr = 'no progress'
          break
        acked += w
      self.held_fds = getattr(self, 'held_fds', {})
      self.held_fds[p] = (fd, seed + k, acked)
      files.append({'path': p, 'acked': acked, 'write_err': werr})
    return {'files': files}

  def op_finish_open_files(self, fsync_every=2, chunk=1 << 20):
    """Close the fds op_write_open_files kept (every `fsync_every`-th one is
    fsync'd first), then read each file's acknowledged bytes back. Returns
    per file: fsync and close errors, and whether the acknowledged bytes
    are all there."""
    out = []
    held = getattr(self, 'held_fds', {})
    for i, (p, (fd, seed, acked)) in enumerate(sorted(held.items())):
      r = {'path': p, 'acked': acked, 'fsync_err': None, 'close_err': None}
      if fsync_every and i % fsync_every == 0:
        r['fsynced'] = True
        try:
          os.fsync(fd)
        except OSError as e:
          r['fsync_err'] = _err(e)['err']
      try:
        os.close(fd)
      except OSError as e:
        r['close_err'] = _err(e)['err']
      r['intact'] = self._prefix_intact(p, acked, seed, chunk)
      out.append(r)
    self.held_fds = {}
    return {'files': out}

  def _prefix_intact(self, path, size, seed, chunk):
    """True when path's first `size` bytes equal pattern(seed)."""
    try:
      fd = os.open(path, os.O_RDONLY)
    except OSError:
      return False
    try:
      # Read the store, not this node's page cache: the pages of a write
      # the store refused may still sit there, clean, after close.
      os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
      off = 0
      while off < size:
        n = min(chunk, size - off)
        if _compare(sr._pread_full(fd, n, off), pattern(seed, off, n),
                    off) is not None:
          return False
        off += n
      return True
    except OSError:
      return False
    finally:
      os.close(fd)

  def op_verify_file(self, path, size, seed, chunk=1 << 20, tail=True):
    """Read path; check size and content against pattern(seed), and with
    `tail` that nothing follows."""
    st = os.stat(path)
    res = {'size': st.st_size, 'size_ok': st.st_size == size,
           'mismatch': None}
    fd = os.open(path, os.O_RDONLY)
    try:
      off = 0
      while off < size:
        n = min(chunk, size - off)
        got = sr._pread_full(fd, n, off)
        mm = _compare(got, pattern(seed, off, n), off)
        if mm is not None:
          res['mismatch'] = mm
          break
        off += n
      extra = os.pread(fd, 16, size) if tail else b''
      if extra:
        res['extra_bytes'] = len(extra)
    finally:
      os.close(fd)
    res['ok'] = res['size_ok'] and res['mismatch'] is None and \
        'extra_bytes' not in res
    return res

  # -- self-verifying records (stress_records.py) ------------------------
  def op_rec_write(self, path, name, runs, writer, gen, fsync=False,
                   blk=sr.BLK):
    """Write records of (writer, gen) over block runs of file `name`."""
    return sr.write_runs(path, sr.file_id_of(name), runs, writer, gen,
                         fsync, blk)

  def op_rec_scan_range(self, path, name, start, count, blk=sr.BLK):
    """Classify blocks [start, start+count) of a record file."""
    return sr.scan_range(path, sr.file_id_of(name), start, count, blk)

  def op_rec_scan(self, path, name, nblocks, blk=sr.BLK):
    """Classify every block of a record file (see stress_records.scan)."""
    return sr.scan(path, sr.file_id_of(name), nblocks, blk)

  def op_rec_shared_stress(self, path, name, nblocks, writer_base, writers,
                           readers, secs, seed, blk=sr.BLK, sync=True,
                           truncater=False):
    """Concurrent overwriters + readers on one shared record file."""
    return sr.SharedFileStress(path, sr.file_id_of(name), nblocks,
                               writer_base, writers, readers, secs, seed,
                               blk, sync=sync, truncater=truncater).run()

  def op_rec_safe_save(self, dirpath, targets, nblocks, writer_base, savers,
                       readers, secs, seed, blk=sr.BLK):
    """Concurrent write-temp/fsync/rename-over savers + whole-file readers."""
    return sr.SafeSaveStress(dirpath, targets, nblocks, writer_base, savers,
                             readers, secs, seed, blk).run()

  def op_rec_fileset(self, dirpath, writer, nfiles, blocks, secs, seed,
                     log_path=None, blk=sr.BLK, retry=False):
    """Rewrite a cycling set of record files, logging each fsynced one."""
    return sr.FileSetWriter(dirpath, writer, nfiles, blocks, secs, seed,
                            blk, log_path, retry).run()

  # ---- timed I/O for the tiering studies (CI/ares) -----------------------
  # Timed here, on the node, so ssh/JSON round trips never enter the numbers.
  # Every byte written follows pattern(seed); reads verify it, so a fast but
  # wrong answer is a failure, not a speedup.

  def op_io_bench(self, path, size, bs, mode='write', access='seq', seed=0,
                  fsync=False, secs_cap=0, verify=True):
    """Write or read `size` bytes of `path` in `bs`-byte requests.

    Args:
      mode: 'write' (creates/truncates) or 'read' (file must exist).
      access: 'seq' or 'rand' (a seeded shuffle of the bs-aligned offsets).
      fsync: write mode: fsync before the clock stops (durable bandwidth).
      secs_cap: stop after this many seconds (0 = do all of size).
    Returns:
      dict: bytes, secs, mb_s, iops, lat_us p50/p99/max, bad (mismatches).
    """
    n = max(1, size // bs)
    offs = [i * bs for i in range(n)]
    if access == 'rand':
      random.Random(f'io:{seed}:{bs}').shuffle(offs)
    if mode == 'write':
      fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    else:
      fd = os.open(path, os.O_RDONLY)
    lat = []
    bad = 0
    done = 0
    t0 = time.perf_counter()
    try:
      for off in offs:
        if mode == 'write':
          d = pattern(seed, off, bs)
          s = time.perf_counter()
          w = 0
          while w < bs:
            k = os.pwrite(fd, d[w:], off + w)
            if k <= 0:
              raise OSError(errno_mod.EIO, f'pwrite no progress at {off + w}')
            w += k
          lat.append(time.perf_counter() - s)
        else:
          s = time.perf_counter()
          d = os.pread(fd, bs, off)
          lat.append(time.perf_counter() - s)
          if verify and d != pattern(seed, off, bs):
            bad += 1
        done += bs
        if secs_cap and time.perf_counter() - t0 > secs_cap:
          break
      if mode == 'write' and fsync:
        os.fsync(fd)
    finally:
      os.close(fd)
    dt = time.perf_counter() - t0
    lat.sort()

    def pct(p):
      return round(lat[min(len(lat) - 1, int(p * len(lat)))] * 1e6, 1)

    return {'bytes': done, 'secs': round(dt, 3),
            'mb_s': round(done / dt / (1 << 20), 2) if dt > 0 else 0.0,
            'iops': round(len(lat) / dt, 1) if dt > 0 else 0.0,
            'lat_us_p50': pct(0.50), 'lat_us_p99': pct(0.99),
            'lat_us_max': pct(1.0), 'bad': bad}

  def op_produce(self, dirpath, count, item_size, seed, interval_s=0.0):
    """Producer: write `count` items into dirpath, each published by an
    atomic rename of `.tmp` to `item<i>` after fsync, carrying its publish
    wall time in an 8-byte header. Returns secs and MB/s."""
    t0 = time.perf_counter()
    for i in range(count):
      tmp = f'{dirpath}/.item{i}.tmp'
      body = pattern(seed + i, 0, item_size)
      fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
      try:
        os.write(fd, int(time.time() * 1e6).to_bytes(8, 'little') + body)
        os.fsync(fd)
      finally:
        os.close(fd)
      os.rename(tmp, f'{dirpath}/item{i}')
      if interval_s:
        time.sleep(interval_s)
    dt = time.perf_counter() - t0
    return {'secs': round(dt, 3),
            'mb_s': round(count * item_size / dt / (1 << 20), 2)}

  def op_consume(self, dirpath, count, item_size, seed, timeout_s=600):
    """Consumer: wait for item0..item<count-1> in order, read and verify
    each. lag = consumer read time - producer publish time (needs the nodes'
    clocks in NTP sync; reported, not asserted). Returns secs, MB/s, lag
    percentiles, bad and missing counts."""
    t0 = time.perf_counter()
    lags = []
    bad = 0
    missing = 0
    for i in range(count):
      p = f'{dirpath}/item{i}'
      while not os.path.exists(p):
        if time.perf_counter() - t0 > timeout_s:
          missing = count - i
          break
        time.sleep(0.002)
      if missing:
        break
      with open(p, 'rb') as f:
        d = f.read()
      now = time.time()
      if len(d) != 8 + item_size or d[8:] != pattern(seed + i, 0, item_size):
        bad += 1
        continue
      lags.append(now - int.from_bytes(d[:8], 'little') / 1e6)
    dt = time.perf_counter() - t0
    lags.sort()

    def pct(q):
      if not lags:
        return None
      return round(lags[min(len(lags) - 1, int(q * len(lags)))] * 1e3, 2)

    got = len(lags)
    return {'secs': round(dt, 3),
            'mb_s': round(got * item_size / dt / (1 << 20), 2) if dt else 0,
            'lag_ms_p50': pct(0.5), 'lag_ms_p99': pct(0.99), 'bad': bad,
            'missing': missing}

  def op_clock(self):
    """This node's wall clock (seconds), for clock-offset estimation."""
    return time.time()

  def op_drop_caches(self):
    """Best effort: drop the kernel page cache so a re-read hits the clio
    tiers rather than the FUSE page cache (needs passwordless sudo; returns
    False when unavailable, and the test records that)."""
    r = subprocess.run(['sudo', '-n', 'sh', '-c',
                        'sync; echo 3 > /proc/sys/vm/drop_caches'],
                       capture_output=True, timeout=60)
    return r.returncode == 0

  def op_sha256(self, path, chunk=1 << 20):
    h = hashlib.sha256()
    n = 0
    with open(path, 'rb') as f:
      while True:
        b = f.read(chunk)
        if not b:
          break
        h.update(b)
        n += len(b)
    return {'sha256': h.hexdigest(), 'size': n}

  def op_read_hex(self, path, off=0, length=-1):
    with open(path, 'rb') as f:
      f.seek(off)
      return f.read(length).hex()

  def op_write_hex(self, path, data_hex, flags='wct'):
    fl = os.O_WRONLY | (os.O_CREAT if 'c' in flags else 0) | \
        (os.O_TRUNC if 't' in flags else 0) | \
        (os.O_APPEND if 'a' in flags else 0)
    fd = os.open(path, fl, 0o644)
    try:
      return os.write(fd, bytes.fromhex(data_hex))
    finally:
      os.close(fd)

  # -- namespace -----------------------------------------------------------
  def op_stat(self, path):
    return _st(os.stat(path))

  def op_lstat(self, path):
    return _st(os.lstat(path))

  def op_exists(self, path):
    return os.path.lexists(path)

  def op_listdir(self, path):
    return sorted(os.listdir(path))

  def op_scandir_count(self, path):
    return sum(1 for _ in os.scandir(path))

  def op_mkdir(self, path, mode=0o755):
    os.mkdir(path, mode)
    return True

  def op_makedirs(self, path):
    os.makedirs(path, exist_ok=True)
    return True

  def op_rmdir(self, path):
    os.rmdir(path)
    return True

  def op_unlink(self, path):
    os.unlink(path)
    return True

  def op_rmtree(self, path):
    shutil.rmtree(path)
    return True

  def op_dir_churn(self, dirpath, ndirs, nfiles):
    """Create ndirs directories of nfiles small files each, removing each one
    right after filling it, and note each one's inode number: every
    directory is deleted while its block's image is likely still due.

    @param dirpath the tree's root (created, then removed)
    @param ndirs directories to create under it
    @param nfiles files per directory
    @return {'inos': [st_ino of every removed directory]}
    """
    inos = []
    os.makedirs(dirpath, exist_ok=True)
    for d in range(ndirs):
      p = os.path.join(dirpath, f'd{d}')
      os.mkdir(p)
      for f in range(nfiles):
        with open(os.path.join(p, f'f{f}'), 'wb') as fh:
          fh.write(b'x' * (16 + f))
      inos.append(os.stat(p).st_ino)
      shutil.rmtree(p)
    os.rmdir(dirpath)
    return {'inos': inos}

  def op_rename(self, src, dst, flags=0):
    if flags == 0:
      os.rename(src, dst)
      return True
    r = _libc.syscall(_SYS_RENAMEAT2, _AT_FDCWD, src.encode(), _AT_FDCWD,
                      dst.encode(), ctypes.c_uint(flags))
    if r != 0:
      e = ctypes.get_errno()
      raise OSError(e, os.strerror(e))
    return True

  def op_link(self, src, dst):
    os.link(src, dst)
    return True

  def op_link_open(self, h, dst):
    """Give the file open as handle h another name (linkat with
    AT_SYMLINK_FOLLOW), without its old one being looked up."""
    r = subprocess.run(['timeout', '-s', 'KILL', '30', 'ln', '-L',
                        f'/proc/{os.getpid()}/fd/{self.fds[h]}', dst],
                       capture_output=True, text=True, check=False)
    if r.returncode != 0:
      raise OSError(f'rc {r.returncode} {r.stderr.strip()[-150:]}')
    return True

  def op_symlink(self, target, path):
    os.symlink(target, path)
    return True

  def op_readlink(self, path):
    return os.readlink(path)

  def op_chmod(self, path, mode):
    os.chmod(path, mode)
    return True

  def op_chown_self(self, path):
    os.chown(path, os.getuid(), os.getgid())
    return True

  def op_utime(self, path, atime_ns, mtime_ns):
    os.utime(path, ns=(atime_ns, mtime_ns))
    return True

  def op_truncate(self, path, size):
    os.truncate(path, size)
    return True

  def op_access(self, path, mode):
    return os.access(path, mode)

  def op_setxattr(self, path, name, value_hex, flags=0):
    os.setxattr(path, name, bytes.fromhex(value_hex), flags)
    return True

  def op_getxattr(self, path, name):
    return os.getxattr(path, name).hex()

  def op_listxattr(self, path):
    return sorted(os.listxattr(path))

  def op_removexattr(self, path, name):
    os.removexattr(path, name)
    return True

  def op_statvfs(self, path):
    s = os.statvfs(path)
    return {'bsize': s.f_bsize, 'blocks': s.f_blocks, 'bfree': s.f_bfree,
            'bavail': s.f_bavail, 'files': s.f_files, 'namemax': s.f_namemax}

  # -- bulk metadata -------------------------------------------------------
  def op_create_many(self, dirpath, prefix, count, size=0, seed=0):
    """Create count files (optionally with size bytes); return failures."""
    fails = []
    for i in range(count):
      p = os.path.join(dirpath, f'{prefix}{i}')
      try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        if size:
          os.write(fd, pattern(seed + i, 0, size))
        os.close(fd)
      except OSError as e:
        fails.append([p, _err(e)['err']])
        if len(fails) > 20:
          break
    return {'created': count - len(fails), 'fails': fails}

  def op_stat_many(self, dirpath, prefix, count, size=None):
    bad = []
    for i in range(count):
      p = os.path.join(dirpath, f'{prefix}{i}')
      try:
        s = os.stat(p)
        if size is not None and s.st_size != size:
          bad.append([p, f'size {s.st_size} != {size}'])
      except OSError as e:
        bad.append([p, _err(e)['err']])
      if len(bad) > 20:
        break
    return {'bad': bad}

  def op_verify_many(self, dirpath, prefix, count, size, seed=0):
    bad = []
    for i in range(count):
      p = os.path.join(dirpath, f'{prefix}{i}')
      try:
        with open(p, 'rb') as f:
          got = f.read()
        if got != pattern(seed + i, 0, size):
          bad.append([p, f'content mismatch len={len(got)}'])
      except OSError as e:
        bad.append([p, _err(e)['err']])
      if len(bad) > 20:
        break
    return {'bad': bad}

  def op_unlink_many(self, dirpath, prefix, count):
    fails = []
    for i in range(count):
      p = os.path.join(dirpath, f'{prefix}{i}')
      try:
        os.unlink(p)
      except OSError as e:
        fails.append([p, _err(e)['err']])
        if len(fails) > 20:
          break
    return {'fails': fails}

  def op_meta_storm(self, dirpath, prefix, count, procs=8, mode='create'):
    """Run a metadata storm from `procs` processes in parallel on one
    directory: process p handles names f'{prefix}{p}_{i}' for i < count.
    mode: 'create' (O_CREAT|O_EXCL), 'stat' or 'unlink'.  Returns the op
    count, the wall seconds and the first failures."""
    script = r'''
import os, sys, json, time
d, prefix, p, count, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
fails = []
t0 = time.time()
for i in range(count):
  path = os.path.join(d, f'{prefix}{p}_{i}')
  try:
    if mode == 'create':
      os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644))
    elif mode == 'stat':
      os.stat(path)
    else:
      os.unlink(path)
  except OSError as e:
    fails.append([path, os.strerror(e.errno)])
    if len(fails) > 10: break
print(json.dumps({'fails': fails, 'secs': time.time() - t0}))
'''
    t0 = time.time()
    ps = [subprocess.Popen([sys.executable, '-c', script, dirpath, prefix,
                            str(p), str(count), mode],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
          for p in range(procs)]
    fails = []
    for pr in ps:
      out, err = pr.communicate()
      try:
        fails += json.loads(out.decode())['fails']
      except Exception:  # noqa: BLE001 -- report the child's crash
        fails.append(['<proc>', (err or out).decode()[-300:]])
    return {'ops': procs * count, 'secs': time.time() - t0,
            'fails': fails[:20], 'nfails': len(fails)}

  @staticmethod
  def _write_load(base, count):
    """Start `count` processes that each rewrite and fsync a 256 MiB file
    base.<i> until terminated: the load a benchmark's write phase leaves
    behind. Returns the processes."""
    script = r'''
import os, sys
buf = b'x' * (2 << 20)
fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT, 0o644)
while True:
  for i in range(128): os.pwrite(fd, buf, i * len(buf))
  os.fsync(fd)
'''
    return [subprocess.Popen([sys.executable, '-c', script, f'{base}.{i}'],
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
            for i in range(count)]

  def op_shared_ocreat(self, dirpath, rounds, procs, start_at, gap_s=0.4,
                       load=0):
    """IO500 ior-hard's open pattern (#1461): `procs` processes on this node
    open(O_RDWR|O_CREAT) the same new name r{r} at the same instant, round
    after round. Round r starts at wall time start_at + r * gap_s on every
    node, so all nodes race on one name; in every other round each process
    adds up to 4 ms of its own, so that some open a name others are just
    creating. Returns, per round, the inode each
    process got, and every failure (O_CREAT on an existing parent must never
    fail). load: processes writing to this node's mount meanwhile."""
    writers = self._write_load(
        f'{dirpath}.load.{os.uname().nodename}', load)
    script = r'''
import os, random, sys, json, time
d, rounds, start, gap = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
inos, fails = {}, []
for r in range(rounds):
  t = start + r * gap
  while True:
    left = t - time.time()
    if left <= 0: break
    time.sleep(min(left, 0.01))
  time.sleep(random.random() * 0.004 * (r % 2))
  path = os.path.join(d, f'r{r}')
  try:
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
    inos[r] = os.fstat(fd).st_ino
    os.close(fd)
  except OSError as e:
    fails.append([r, os.strerror(e.errno)])
print(json.dumps({'inos': inos, 'fails': fails}))
'''
    ps = [subprocess.Popen([sys.executable, '-c', script, dirpath,
                            str(rounds), str(start_at), str(gap_s)],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
          for _ in range(procs)]
    inos, fails = [], []
    for pr in ps:
      out, err = pr.communicate()
      try:
        j = json.loads(out.decode())
        inos.append(j['inos'])
        fails += j['fails']
      except Exception:  # noqa: BLE001 -- report the child's crash
        fails.append([-1, (err or out).decode()[-300:]])
    dead = sum(w.poll() is not None for w in writers)
    for w in writers:
      w.kill()
      w.wait()
    if dead:
      fails.append([-1, f'{dead} of the load writers failed'])
    return {'inos': inos, 'fails': fails[:20], 'nfails': len(fails)}

  def op_unlink_ocreat_race(self, dirpath, names, rounds, node, nodes,
                            start_at, gap_s=1.2, busy=False, overlap=False):
    """#1323: open(O_CREAT|O_TRUNC) right after another node unlinked the
    name. Round r starts at wall time start_at + r * gap_s on every node.
    At the start every node stats names n0..n{names-1} (a positive dentry
    for each); at 0.3 * gap_s node u = r % nodes unlinks them all. At 0.5 *
    gap_s node u + 1 opens each with O_WRONLY|O_CREAT|O_TRUNC, writes 8
    bytes and closes (it creates them anew); at 0.75 * gap_s node u + 2
    does the same (its dentries name the unlinked files; the names now
    hold the new ones). Opens never overlap, so no two nodes race to create
    one name. O_CREAT on an existing parent must never fail. Returns the
    failures, how many opens ran, and, on the unlinking node, how many
    rounds its unlinks finished before the first opens began. busy: a
    thread on every node creates and unlinks other names in the same
    directory throughout, so this node's own changes there often hold the
    directory when another node's unlink is announced. overlap: node u + 1
    opens at 0.3 * gap_s too, while u's unlinks are still going on (any
    order of an unlink and an O_CREAT open is legal; ENOENT never is)."""
    script = r'''
import os, sys, json, threading, time
d, names, rounds, node, nodes, start, gap, busy, overlap = (sys.argv[1],
    int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]),
    float(sys.argv[6]), float(sys.argv[7]), sys.argv[8] == '1',
    sys.argv[9] == '1')
stop = start + rounds * gap + 0.2
def churn():
  i = 0
  while time.time() < stop:
    p = os.path.join(d, f'b{node}_{i % 64}')
    try:
      os.close(os.open(p, os.O_WRONLY | os.O_CREAT, 0o644))
      os.unlink(p)
    except OSError: pass
    i += 1
if busy: threading.Thread(target=churn, daemon=True).start()
def at(t):
  while True:
    left = t - time.time()
    if left <= 0: return
    time.sleep(min(left, 0.005))
fails, opens, unlinked_in_time = [], 0, 0
for r in range(rounds):
  t = start + r * gap
  at(t)
  for k in range(names):
    try: os.stat(os.path.join(d, f'n{k}'))
    except OSError: pass
  at(t + 0.3 * gap)
  role = (node - r) % nodes
  if role == 0:
    for k in range(names):
      try: os.unlink(os.path.join(d, f'n{k}'))
      except OSError: pass
    if time.time() < t + 0.5 * gap: unlinked_in_time += 1
    continue
  if role > 2:
    continue
  at(t + ((0.3 if overlap else 0.5) if role == 1 else 0.75) * gap)
  for k in range(names):
    try:
      fd = os.open(os.path.join(d, f'n{k}'),
                   os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
      os.write(fd, b'%08d' % r)
      os.close(fd)
    except OSError as e:
      fails.append([r, k, os.strerror(e.errno)])
    opens += 1
print(json.dumps({'fails': fails, 'opens': opens,
                  'unlinked_in_time': unlinked_in_time}))
'''
    pr = subprocess.Popen([sys.executable, '-c', script, dirpath, str(names),
                           str(rounds), str(node), str(nodes), str(start_at),
                           str(gap_s), '1' if busy else '0',
                           '1' if overlap else '0'],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = pr.communicate()
    try:
      j = json.loads(out.decode())
    except Exception:  # noqa: BLE001 -- report the child's crash
      return {'fails': [[-1, -1, (err or out).decode()[-300:]]], 'nfails': 1,
              'opens': 0, 'unlinked_in_time': 0}
    by_k = [0] * names
    for f in j['fails']:
      if 0 <= f[1] < names:
        by_k[f[1]] += 1
    return {'fails': j['fails'][:20], 'nfails': len(j['fails']),
            'by_k': by_k, 'opens': j['opens'],
            'unlinked_in_time': j['unlinked_in_time']}

  def op_shared_fsync(self, path, node, nodes, procs, segs, rec=47008,
                      mode='write', job_env=False):
    """IO500 ior-hard on one shared file: rank k = node * procs + p (of
    nodes * procs) writes record (s * ranks + k) for s < segs, each word
    (k << 40) | s, then fsyncs; every fsync of every process must succeed
    (shared-file writers fsync at once). mode='verify' reads this node's
    procs' share back instead (rank k reads record (s * ranks + k + procs)
    % ranks, another node's) and reports wrong records. job_env: the
    processes carry Open MPI's world / local sizes, as the ranks of a job
    spanning `nodes` nodes would."""
    script = r'''
import os, sys, json, struct
path, k, ranks, segs, rec, mode = (sys.argv[1], int(sys.argv[2]),
    int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
def rec_bytes(r, s):
  w = struct.pack('<Q', (r << 40) | s)
  return (w * (rec // 8 + 1))[:rec]
bad, err = [], None
if mode == 'write':
  fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
  for s in range(segs):
    os.pwrite(fd, rec_bytes(k, s), (s * ranks + k) * rec)
  try:
    os.fsync(fd)
  except OSError as e:
    err = os.strerror(e.errno)
  os.close(fd)
else:
  r = (k + ranks // 2) % ranks
  fd = os.open(path, os.O_RDONLY)
  for s in range(segs):
    got = os.pread(fd, rec, (s * ranks + r) * rec)
    if got != rec_bytes(r, s):
      bad.append([r, s, len(got)])
  os.close(fd)
print(json.dumps({'fsync_err': err, 'bad': bad[:5], 'nbad': len(bad)}))
'''
    ranks = nodes * procs
    env = dict(os.environ)
    if job_env:
      env['OMPI_COMM_WORLD_SIZE'] = str(ranks)
      env['OMPI_COMM_WORLD_LOCAL_SIZE'] = str(procs)
    ps = [subprocess.Popen([sys.executable, '-c', script, path,
                            str(node * procs + q), str(ranks), str(segs),
                            str(rec), mode],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           env=env)
          for q in range(procs)]
    errs, bad, nbad = [], [], 0
    for pr in ps:
      out, perr = pr.communicate()
      try:
        j = json.loads(out.decode())
        if j['fsync_err']:
          errs.append(j['fsync_err'])
        bad += j['bad']
        nbad += j['nbad']
      except Exception:  # noqa: BLE001 -- report the child's crash
        errs.append((perr or out).decode()[-300:])
    return {'fsync_errs': errs[:8], 'nerr': len(errs), 'bad': bad[:8],
            'nbad': nbad}

  def op_fstat_after_write(self, dirpath, procs=8, count=400, seed=0):
    """git checkout's pattern from `procs` processes at once: write a file
    of 16-64 KiB in 16 KiB chunks, fstat the descriptor before close, stat
    after. Every size seen must be the bytes written (a stale size there is
    what git records in its index, #1452). Returns the mismatches."""
    script = r'''
import os, sys, json, random
d, p, count, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
rnd = random.Random(seed * 1000 + p)
bad = []
os.makedirs(os.path.join(d, f'p{p}'), exist_ok=True)
for i in range(count):
  path = os.path.join(d, f'p{p}', f'f{i}.c')
  size = rnd.randint(16385, 65536)
  buf = os.urandom(size)
  fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
  off = 0
  while off < size:
    off += os.write(fd, buf[off:off + 16384])
  fs = os.fstat(fd).st_size
  os.close(fd)
  st = os.stat(path).st_size
  if fs != size or st != size:
    bad.append([path, size, fs, st])
print(json.dumps({'bad': bad}))
'''
    os.makedirs(dirpath, exist_ok=True)
    ps = [subprocess.Popen([sys.executable, '-c', script, dirpath, str(p),
                            str(count), str(seed)],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
          for p in range(procs)]
    bad = []
    for pr in ps:
      out, err = pr.communicate()
      try:
        bad += json.loads(out.decode())['bad']
      except Exception:  # noqa: BLE001 -- report the child's crash
        bad.append(['<proc>', (err or out).decode()[-300:]])
    return {'files': procs * count, 'nbad': len(bad), 'bad': bad[:10]}

  def op_tagged_files(self, dirpath, node, procs, mib, mode='write'):
    """Write (mode='write') or verify (mode='verify') `procs` files of `mib`
    MiB each, one process per file, in 2 MiB transfers. Every 8-byte word is
    (fid << 40) | (offset / 8) with fid = node * 1000 + p, so a wrong word
    names exactly whose bytes came back (#1462). Writes fsync. Returns the
    first bad ranges (file, offset, the fid/offset found there)."""
    script = r"""
import os, sys, json, array
d, node, p, mib, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
fid = node * 1000 + p
path = os.path.join(d, f'f_{node}_{p}')
X = 2 << 20
def block(off):
  return array.array('Q', ((fid << 40) | ((off >> 3) + k) for k in range(X >> 3)))
bad = []
if mode == 'write':
  fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
  for off in range(0, mib << 20, X):
    os.pwrite(fd, block(off).tobytes(), off)
  os.fsync(fd); os.close(fd)
else:
  fd = os.open(path, os.O_RDONLY)
  for off in range(0, mib << 20, X):
    got = os.pread(fd, X, off)
    want = block(off).tobytes()
    if got != want:
      w = array.array('Q'); w.frombytes(got[:len(got) & ~7])
      e = array.array('Q'); e.frombytes(want)
      i = next((k for k in range(min(len(w), len(e))) if w[k] != e[k]), len(w))
      v = w[i] if i < len(w) else 0
      bad.append([path, off + 8 * i, len(got), v >> 40, (v & ((1 << 40) - 1)) * 8])
      if len(bad) > 4: break
  os.close(fd)
print(json.dumps({'bad': bad}))
"""
    os.makedirs(dirpath, exist_ok=True)
    ps = [subprocess.Popen([sys.executable, '-c', script, dirpath, str(node),
                            str(p), str(mib), mode],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
          for p in range(procs)]
    bad = []
    for pr in ps:
      out, err = pr.communicate()
      try:
        bad += json.loads(out.decode())['bad']
      except Exception:  # noqa: BLE001 -- report the child's crash
        bad.append(['<proc>', (err or out).decode()[-300:]])
    return {'nbad': len(bad), 'bad': bad[:10]}

  def op_rename_storm(self, root, dirs, iters, seed):
    """Rename random directories of `dirs` (paths relative to root) into one
    another for `iters` rounds; the set of names each directory has is
    tracked so later rounds keep hitting live directories.  Returns errno
    counts; the caller checks the tree afterwards."""
    rng = random.Random(seed)
    names = list(dirs)
    counts = {}
    for _ in range(iters):
      a, b = rng.choice(names), rng.choice(names)
      src = os.path.join(root, a)
      leaf = f'm{seed}_{rng.randrange(1 << 30)}'
      dst = os.path.join(root, b, leaf)
      try:
        os.rename(src, dst)
        counts['ok'] = counts.get('ok', 0) + 1
        # Anything under a moved: its relative names change.
        rel = os.path.relpath(dst, root)
        names = [rel + x[len(a):] if x == a or x.startswith(a + '/') else x
                 for x in names]
      except OSError as e:
        k = errno_mod.errorcode.get(e.errno, str(e.errno))
        counts[k] = counts.get(k, 0) + 1
        if e.errno == errno_mod.ENOENT:
          # Another node moved it: learn the tree as it is now.
          names = [os.path.relpath(os.path.join(dp, d), root)
                   for dp, dns, _ in os.walk(root) for d in dns] or names
    return counts

  def _own_rename_once(self, src, dst, payload):
    """Rename this node's directory src -> dst, then at once look the new
    name up, open the file in it and list it, and check the old name is
    gone. Returns None, or what went wrong."""
    try:
      os.rename(src, dst)
    except OSError as e:
      return f'rename {src} -> {dst}: {os.strerror(e.errno)}'
    try:
      if not stat_mod.S_ISDIR(os.stat(dst).st_mode):
        return f'stat {dst}: not a directory'
      with open(os.path.join(dst, 'f'), 'rb') as f:
        if f.read() != payload:
          return f'{dst}/f: wrong contents'
      if sorted(os.listdir(dst)) != ['e', 'f']:
        return f'listdir {dst}: {sorted(os.listdir(dst))}'
      os.stat(os.path.join(dst, 'e'))
    except OSError as e:
      return f'after rename to {dst}: {e.strerror} on {e.filename}'
    if os.path.lexists(src):
      return f'{src} still exists after it was renamed'
    return None

  def op_own_rename_visible(self, root, storm_dirs, own, iters, seed):
    """A process sees its own completed rename (#1471): this node renames its
    private directory `own`/a/d <-> `own`/b/d over and over, and right after
    each rename stats the new name, reads the file in it and lists it, while
    a thread on this node (and every other node) renames the sibling
    directories `storm_dirs` (relative to root) into one another. Returns
    the storm's errno counts, the number of own renames and every failure
    seen after one (none is allowed)."""
    out = {}

    def storm():
      out['storm'] = self.op_rename_storm(root, storm_dirs, iters, seed)

    t = threading.Thread(target=storm)
    t.start()
    payload = f'own {own}'.encode() * 64
    a, b = os.path.join(own, 'a', 'd'), os.path.join(own, 'b', 'd')
    n, bad = 0, []
    while t.is_alive() or n < 200:
      src, dst = (a, b) if n % 2 == 0 else (b, a)
      err = self._own_rename_once(src, dst, payload)
      n += 1
      if err is not None:
        bad.append(err)
        if len(bad) >= 20 or not os.path.isdir(src) and \
            not os.path.isdir(dst):
          break
        if os.path.isdir(src) and not os.path.isdir(dst):
          n -= 1  # the rename failed: try the same direction again
    t.join()
    return {'storm': out.get('storm', {}), 'own_renames': n, 'bad': bad}

  def op_race_dirs(self, paths, mode, seed):
    """One side of an rmdir-vs-create race: visit `paths` in a seeded random
    order and either rmdir each (mode 'rmdir') or create a file inside each
    (mode 'create').  Returns {path: errno name or 'ok'}."""
    order = list(paths)
    random.Random(seed).shuffle(order)
    out = {}
    for d in order:
      try:
        if mode == 'rmdir':
          os.rmdir(d)
        else:
          os.close(os.open(os.path.join(d, 'x'), os.O_CREAT | os.O_WRONLY,
                           0o644))
        out[d] = 'ok'
      except OSError as e:
        out[d] = errno_mod.errorcode.get(e.errno, str(e.errno))
    return out

  def op_readdir_check(self, path, rounds=1):
    """List `path` `rounds` times; report the entry counts and any names
    listed twice within one listing."""
    sizes, dups = [], []
    for _ in range(rounds):
      names = os.listdir(path)
      sizes.append(len(names))
      if len(set(names)) != len(names):
        seen = set()
        dups += [x for x in names if x in seen or seen.add(x)][:5]
    return {'sizes': sizes, 'dups': dups[:20]}

  def op_tree_manifest(self, root):
    """Walk root; return {relpath: [type, size, perm, sha256|target]}."""
    out = {}
    for dp, dns, fns in os.walk(root):
      for d in dns:
        p = os.path.join(dp, d)
        s = os.lstat(p)
        if stat_mod.S_ISLNK(s.st_mode):
          out[os.path.relpath(p, root)] = ['l', 0, 0, os.readlink(p)]
        else:
          out[os.path.relpath(p, root)] = ['d', 0, stat_mod.S_IMODE(
              s.st_mode), '']
      for f in fns:
        p = os.path.join(dp, f)
        s = os.lstat(p)
        rel = os.path.relpath(p, root)
        if stat_mod.S_ISLNK(s.st_mode):
          out[rel] = ['l', 0, 0, os.readlink(p)]
        else:
          h = hashlib.sha256()
          with open(p, 'rb') as fh:
            for b in iter(lambda: fh.read(1 << 20), b''):
              h.update(b)
          out[rel] = ['f', s.st_size, stat_mod.S_IMODE(s.st_mode),
                      h.hexdigest()]
    return out

  # -- coherence workloads (#995, #1028; see coherence.py) ---------------
  def op_grow_writers(self, path, writers, chunk, nchunks, seed, procs=True):
    """Writers extend one file concurrently; return the verification."""
    return coherence.grow_writers(path, writers, chunk, nchunks, seed,
                                  pattern, procs)

  def op_hole_model(self, dirpath, procs, rounds, seed, **kw):
    import hole_model
    return hole_model.run(dirpath, procs=procs, rounds=rounds, seed=seed, **kw)

  def op_reread_own(self, path, secs, pages=16, readers=3):
    return coherence.reread_own(path, secs, pages, readers)

  def op_spin_pages(self, path, first, count, secs):
    return coherence.spin_pages(path, first, count, secs)

  def op_share_page(self, path, who, n, secs, seed=0):
    return coherence.share_page(path, who, n, secs, seed=seed)

  def op_share_mapped(self, path, who, n, secs, pages, by_page=True, seed=0):
    return coherence.share_mapped(path, who, n, secs, pages, by_page,
                                  seed=seed)

  def op_check_shared_page(self, path, last):
    return coherence.check_shared_page(path, last)

  def op_mmap_rw_fault(self, path, opt2=False):
    """xfstests mmap-rw-fault (generic/647, generic/729 with opt2)."""
    return coherence.mmap_rw_fault(path, opt2)

  def op_dio_vs_readahead(self, path, secs, size=8 << 20, seed=0):
    """xfstests aio-dio-invalidate-readahead (generic/209)."""
    return coherence.dio_vs_readahead(path, secs, size, seed)

  def op_cycle_write(self, path, secs, size=655360, readers=4):
    """xfstests aio-dio-cycle-write with buffered readers (generic/451)."""
    return coherence.cycle_write(path, secs, size, readers)

  def op_read_tree(self, root):
    """Read every regular file under root to its end (1 MiB reads, as
    tree_manifest does) and keep going past errors. Returns the file and
    byte counts and the errors seen ([relpath, errno name], first 20).
    A read that never returns is the caller's HANG (#1321)."""
    files, nbytes, errs = 0, 0, []
    for dp, _, fns in os.walk(root):
      for f in fns:
        p = os.path.join(dp, f)
        try:
          if stat_mod.S_ISLNK(os.lstat(p).st_mode):
            continue
          with open(p, 'rb') as fh:
            for b in iter(lambda: fh.read(1 << 20), b''):
              nbytes += len(b)
          files += 1
        except OSError as e:
          errs.append([os.path.relpath(p, root),
                       errno_mod.errorcode.get(e.errno, str(e.errno))])
    return {'files': files, 'bytes': nbytes, 'errs': errs[:20],
            'nerrs': len(errs)}

  # -- shell ---------------------------------------------------------------
  def op_sh(self, cmd, cwd=None, env=None, timeout=600):
    """Run a shell command; return rc and the tails of stdout/stderr."""
    e = dict(os.environ)
    if env:
      e.update(env)
    p = subprocess.run(['bash', '-c', cmd], cwd=cwd, env=e,
                       capture_output=True, timeout=timeout)
    return {'rc': p.returncode,
            'out': p.stdout.decode(errors='replace')[-6000:],
            'err': p.stderr.decode(errors='replace')[-6000:]}

  def op_op_stalls(self, dirs, tag, secs, slow_ms=200.0, threads=3):
    """What a user sees while a node fails: for `secs`, `threads` threads per
    kind of metadata operation repeat it over `dirs` (each holds a file
    'old'). Returns, per kind, the count, and [start (wall time), ms, errno
    name or '', directory, applied] of every operation that took slow_ms or
    failed. applied, for a failed create or chmod: whether the file is there
    after all, or the mode it asked for (other threads change it too)."""
    kinds = {
        'stat': lambda d, x: os.stat(f'{d}/old'),
        'list': lambda d, x: os.listdir(d),
        'chmod': lambda d, x: os.chmod(f'{d}/old', 0o600 + x % 8),
        'create': lambda d, x: os.close(os.open(
            f'{d}/{tag}_{x}', os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)),
        'unlink': lambda d, x: os.unlink(f'{d}/{tag}_{x}'),
    }
    out = {k: {'n': 0, 'slow': []} for k in kinds}
    lock, stop_at = threading.Lock(), time.time() + secs

    def one(kind, d, x):
      t0, err = time.time(), ''
      try:
        kinds[kind](d, x)
      except OSError as e:
        err = errno_mod.errorcode.get(e.errno, str(e.errno))
      ms = (time.time() - t0) * 1000.0
      applied = ''
      if err and kind == 'create':
        applied = 'there' if os.path.lexists(f'{d}/{tag}_{x}') else 'not there'
      elif err and kind == 'chmod':
        try:
          now = os.stat(f'{d}/old').st_mode & 0o777
          applied = 'mode set' if now == 0o600 + x % 8 else 'mode not set'
        except OSError:
          applied = 'unknown'
      with lock:
        out[kind]['n'] += 1
        if ms >= slow_ms or err:
          out[kind]['slow'].append([t0, round(ms, 1), err,
                                    os.path.basename(d), applied])
      return not err

    def run(todo, t):
      x = t
      while time.time() < stop_at:
        ok = True
        for kind in todo:  # an unlink only follows a create that worked
          ok = ok and one(kind, dirs[x % len(dirs)], x)
        x += threads
        time.sleep(0.01)

    ths = [threading.Thread(target=run, args=(todo, t), daemon=True)
           for todo in (['stat'], ['list'], ['chmod'], ['create', 'unlink'])
           for t in range(threads)]
    for th in ths:
      th.start()
    for th in ths:
      th.join()
    return out

  def op_grow_and_fsync(self, own, others, secs, blk=4096):
    """For `secs`: one thread per path in `own` appends a block and fsyncs,
    over and over, while other threads stat `own` and `others`. Block k is
    filled with byte k % 251 + 1. Returns the blocks each own file had at its
    last fsync, the number of stats, and every error or stat below what this
    node had fsynced before: [wall time, what, path, detail]."""
    synced, errs = {p: 0 for p in own}, []
    lock, stop_at = threading.Lock(), time.time() + secs
    stats = [0]

    def note(t0, what, path, detail):
      with lock:
        errs.append([t0, what, '/'.join(path.split('/')[-2:]), detail])

    def grow(path):
      fd = os.open(path, os.O_WRONLY)
      try:
        k = 0
        while time.time() < stop_at:
          t0 = time.time()
          os.pwrite(fd, bytes([k % 251 + 1]) * blk, k * blk)
          os.fsync(fd)
          k += 1
          synced[path] = k
      except OSError as e:
        note(t0, 'write or fsync', path, str(e))
      finally:
        os.close(fd)

    def look(paths):
      while time.time() < stop_at:
        for p in paths:
          t0, least = time.time(), synced.get(p, 0) * blk
          try:
            size = os.stat(p).st_size
            if size < least:
              note(t0, 'stat', p, f'{size} bytes, {least} fsynced')
          except OSError as e:
            note(t0, 'stat', p, str(e))
          stats[0] += 1
        time.sleep(0.001)

    ths = [threading.Thread(target=grow, args=(p,), daemon=True) for p in own]
    ths += [threading.Thread(target=look, args=(ps,), daemon=True)
            for ps in (own, own, others)]
    for th in ths:
      th.start()
    for th in ths:
      th.join()
    return {'synced': synced, 'stats': stats[0], 'errs': errs}

  def op_make_names(self, dirs, tag, secs, threads=8):
    """For `secs`, create files with names never used before, spread over
    `dirs`; each holds its own name, and every second one is fsynced, and its
    directory too. Of every four, two are removed again at once. Three more
    threads stat, list and chmod in the same directories. Returns [count made,
    [wall time, ms, errno name, name, 'create' or 'unlink'] per failure]. The
    names that should exist are kept for op_check_names, and so are those
    whose unlink said ENOENT: is the file gone, or was this node's view old?"""
    made, errs, self.odd_names, self.gone_names = {}, [], [], {}
    lock, stop_at = threading.Lock(), time.time() + secs

    def run(t):
      x = t
      while time.time() < stop_at:
        d, name = dirs[x % len(dirs)], f'{tag}_{x}'
        sync, t0 = (x // threads) % 2 == 1, time.time()
        try:
          fd = os.open(f'{d}/{name}', os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                       0o644)
          try:
            os.write(fd, name.encode())
            if sync:
              os.fsync(fd)
          finally:
            os.close(fd)
          if sync:  # the name too: fsync the directory
            dfd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
            try:
              os.fsync(dfd)
            finally:
              os.close(dfd)
          with lock:
            made[f'{d}/{name}'] = [t0, round((time.time() - t0) * 1e3), sync]
          if (x // threads) % 4 < 2:
            unlink(f'{d}/{name}')
        except OSError as e:
          with lock:
            errs.append([t0, round((time.time() - t0) * 1e3),
                         errno_mod.errorcode.get(e.errno, str(e.errno)),
                         f'{d}/{name}', 'create'])
        x += threads

    def unlink(path):
      t0, err = time.time(), ''
      try:
        os.unlink(path)
      except OSError as e:
        err = errno_mod.errorcode.get(e.errno, str(e.errno))
      with lock:
        if err != 'ENOENT':
          if not err:
            self.gone_names[path] = [t0] + made.pop(path)[1:]
        else:
          self.odd_names.append([path, t0] + made.pop(path)[2:])
        if err:
          errs.append([t0, round((time.time() - t0) * 1e3), err, path,
                       'unlink'])

    def others(op):
      x = 0
      while time.time() < stop_at:
        try:
          op(dirs[x % len(dirs)], x)
        except OSError:
          pass
        x += 1
        time.sleep(0.005)

    ths = [threading.Thread(target=run, args=(t,), daemon=True)
           for t in range(threads)]
    ths += [threading.Thread(target=others, args=(op,), daemon=True) for op in
            (lambda d, x: os.stat(d), lambda d, x: os.listdir(d),
             lambda d, x: os.chmod(d, 0o755 - x % 2))]
    for th in ths:
      th.start()
    for th in ths:
      th.join()
    self.made_names = made
    return [len(made), errs]

  def op_names_state(self):
    """What op_check_names compares with, for a check on another node."""
    return [self.made_names, self.odd_names, self.gone_names]

  def op_check_names(self, dirs, state=None):
    """Which names of the last op_make_names (or of `state`, the
    op_names_state of another node) are missing or do not hold their own name,
    or are still there although their unlink succeeded. Returns [path, what,
    wall time made or removed, ms, fsynced] for each, and the names whose
    unlink said ENOENT: [path, wall time, fsynced, listed]."""
    made, odd_names, gone = state or self.op_names_state()
    have = {}
    for d in dirs:
      have[d] = set(os.listdir(d))
    bad = []
    for path, (t0, ms, sync) in gone.items():
      d, name = os.path.split(path)
      what = 'removed but listed' if name in have[d] else ''
      if os.path.exists(path):
        what += ' removed but can be opened'
      if what:
        bad.append([path, what.strip(), t0, ms, sync])
    for path, (t0, ms, sync) in made.items():
      d, name = os.path.split(path)
      what = '' if name in have[d] else 'not listed'
      try:
        with open(path, encoding='utf-8') as f:
          if f.read() != name:
            what += ' wrong content'
      except OSError as e:
        what += ' open: ' + errno_mod.errorcode.get(e.errno, str(e.errno))
      if what:
        bad.append([path, what.strip(), t0, ms, sync])
    odd = [o + [os.path.basename(o[0]) in have[os.path.dirname(o[0])]]
           for o in odd_names]
    return [bad, odd]

  def op_truncate_many(self, paths, size, trunc):
    """Truncate every path at once, one thread each: with open(O_TRUNC) if
    trunc, else to `size`. Returns [path, errno name] per failure."""
    errs = []

    def one(p):
      try:
        if trunc:
          os.close(os.open(p, os.O_WRONLY | os.O_TRUNC))
        else:
          os.truncate(p, size)
      except OSError as e:
        errs.append([p, errno_mod.errorcode.get(e.errno, str(e.errno))])

    ths = [threading.Thread(target=one, args=(p,), daemon=True) for p in paths]
    for th in ths:
      th.start()
    for th in ths:
      th.join()
    return errs

  def op_abort_mount(self, mnt):
    """Abort the FUSE connection behind mnt, then lazily unmount it.

    Reads /proc/self/mountinfo (never stat()s the possibly-hung mount) to
    find the device minor, which is the fusectl connection number.
    """
    aborted = False
    with open('/proc/self/mountinfo') as f:
      for line in f:
        parts = line.split()
        if parts[4] == mnt and 'fuse' in line:
          minor = parts[2].split(':')[1]
          ap = f'/sys/fs/fuse/connections/{minor}/abort'
          try:
            with open(ap, 'w') as af:
              af.write('1')
            aborted = True
          except OSError:
            pass
    subprocess.run(['fusermount3', '-u', '-z', mnt], capture_output=True)
    return aborted

  def op_is_mounted(self, mnt):
    with open('/proc/self/mountinfo') as f:
      return any(line.split()[4] == mnt for line in f)

  def op_hostname(self):
    return os.uname().nodename

  def op_ping(self):
    return True


def _compare(got, want, base_off):
  """Return None when equal, else a description of the first difference."""
  if got == want:
    return None
  n = min(len(got), len(want))
  first = next((i for i in range(n) if got[i] != want[i]), n)
  zero_run = got[first:first + 64] == bytes(len(got[first:first + 64]))
  return {'offset': base_off + first, 'got_len': len(got),
          'want_len': len(want), 'got_is_zero': zero_run}


def main():
  agent = Agent()
  out_lock = threading.Lock()

  def reply(obj):
    with out_lock:
      sys.stdout.write(json.dumps(obj) + '\n')
      sys.stdout.flush()

  reply({'id': 0, 'ok': True, 'ret': {'host': os.uname().nodename,
                                      'pid': os.getpid()}})
  for line in sys.stdin:
    line = line.strip()
    if not line:
      continue
    req = json.loads(line)
    rid = req.get('id')
    fn = getattr(agent, 'op_' + req['op'], None)
    if fn is None:
      reply({'id': rid, 'ok': False, 'err': f'unknown op {req["op"]}'})
      continue
    if req['op'] == 'exit':
      break
    box = {}

    args_ = req.get('args', {})
    if req['op'] == 'sh' and 'timeout' not in args_:
      # The caller's deadline is the request's `timeout`; without this the
      # shell ran under op_sh's own 600 s default whatever the test asked.
      args_['timeout'] = req.get('timeout', 600)

    def run(fn=fn, args=args_, box=box):
      t0 = time.monotonic()
      try:
        box['r'] = {'ok': True, 'ret': fn(**args)}
      except OSError as e:
        box['r'] = _err(e)
      except subprocess.TimeoutExpired as e:
        box['r'] = {'ok': False, 'hang': True, 'err': f'sh timeout {e}'}
      except Exception as e:  # pylint: disable=broad-except
        box['r'] = {'ok': False, 'err': f'{type(e).__name__}: {e}'}
      box['ms'] = (time.monotonic() - t0) * 1000.0

    th = threading.Thread(target=run, daemon=True)
    t0 = time.monotonic()
    th.start()
    th.join(req.get('timeout', 120))
    if th.is_alive():
      reply({'id': rid, 'ok': False, 'hang': True,
             'err': f'op {req["op"]} exceeded {req.get("timeout", 120)}s',
             'ms': (time.monotonic() - t0) * 1000.0})
      continue
    r = box['r']
    r['id'] = rid
    r['ms'] = box.get('ms', 0.0)
    reply(r)


if __name__ == '__main__':
  main()
