"""Data-coherence workloads run by the per-node agent (agent.py).

Two families of silent-wrong-data bugs a FUSE filesystem with its own caches
can have, each reproduced here the way the original report saw it:

* grow_writers (#995): several writers extend one file at once, each owning
  every W-th chunk. Every write returns success; the file must then read
  back byte-exact, through the page cache and through O_DIRECT.
* the O_DIRECT / page-cache family (#1028), after the xfstests that
  flaked: mmap_rw_fault (generic/647, generic/729 with opt2), dio_vs_
  readahead (generic/209: aio-dio-invalidate-readahead) and cycle_write
  (generic/451: aio-dio-cycle-write with buffered readers).

Every function returns a dict whose 'bad' list is empty on success; entries
describe the first mismatches (offset, what was found) so a failure in a
long run is diagnosable from the result alone.
"""

import ctypes
import mmap
import os
import random
import struct
import threading
import time

PAGE = mmap.PAGESIZE

_libc = ctypes.CDLL(None, use_errno=True)
# x86_64 syscall numbers of the native AIO interface (no libaio needed).
_SYS_IO_SETUP, _SYS_IO_DESTROY, _SYS_IO_GETEVENTS, _SYS_IO_SUBMIT = (
    206, 207, 208, 209)
_IOCB_CMD_PWRITE = 1


def _sys(nr, *args):
  r = _libc.syscall(ctypes.c_long(nr), *args)
  if r < 0:
    e = ctypes.get_errno()
    raise OSError(e, os.strerror(e))
  return r


class Aio:
  """A native AIO context (io_setup) for O_DIRECT writes via io_submit.

  An asynchronous O_DIRECT write takes a different kernel path from a
  synchronous one: the kernel cannot invalidate the page cache after it in
  the submitting call (generic/451's aio-dio-cycle-write).
  """

  def __init__(self):
    self.ctx = ctypes.c_ulong(0)
    _sys(_SYS_IO_SETUP, ctypes.c_long(1), ctypes.byref(self.ctx))

  def close(self):
    """io_destroy the context."""
    _libc.syscall(ctypes.c_long(_SYS_IO_DESTROY), self.ctx)

  def pwrite(self, fd, buf, off):
    """Submit one write and reap it.

    @param fd   file descriptor (O_DIRECT)
    @param buf  page-aligned writable buffer (mmap)
    @param off  file offset
    @return bytes written (the event's result)
    """
    addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    # struct iocb (linux/aio_abi.h, little endian): data, key, rw_flags,
    # opcode, reqprio, fildes, buf, nbytes, offset, reserved2, flags, resfd.
    iocb = ctypes.create_string_buffer(struct.pack(
        '<QIIHhIQQqQII', 0, 0, 0, _IOCB_CMD_PWRITE, 0, fd, addr, len(buf),
        off, 0, 0, 0), 64)
    ptrs = (ctypes.c_void_p * 1)(ctypes.addressof(iocb))
    _sys(_SYS_IO_SUBMIT, self.ctx, ctypes.c_long(1), ptrs)
    ev = ctypes.create_string_buffer(32)  # struct io_event
    while _sys(_SYS_IO_GETEVENTS, self.ctx, ctypes.c_long(1),
               ctypes.c_long(1), ev, None) != 1:
      pass
    res = struct.unpack('<QQqq', ev.raw)[2]
    if res < 0:
      raise OSError(-res, os.strerror(-res))
    return res


def _aligned(n):
  """Page-aligned anonymous buffer of n bytes (O_DIRECT needs alignment)."""
  return mmap.mmap(-1, max(n, PAGE))


def _pwrite_all(fd, data, off):
  """pwrite data at off, continuing after short writes."""
  mv = memoryview(data)
  done = 0
  while done < len(mv):
    k = os.pwrite(fd, mv[done:], off + done)
    if k <= 0:
      raise OSError(5, f'pwrite made no progress at {off + done}')
    done += k


def _diff(got, want, off, limit=4):
  """Describe up to `limit` mismatching 4 KiB pages of got vs want."""
  out = []
  for p in range(0, max(len(got), len(want)), PAGE):
    g = bytes(got[p:p + PAGE])
    w = bytes(want[p:p + PAGE])
    if g == w:
      continue
    out.append({'off': off + p, 'got_zero': g == bytes(len(g)),
                'got_len': len(g), 'want_len': len(w),
                'got_head': g[:8].hex(), 'want_head': w[:8].hex()})
    if len(out) >= limit:
      break
  return out


def _read_file(path, size, direct):
  """Read [0, size) of path, buffered or with O_DIRECT; return bytes."""
  flags = os.O_RDONLY | (os.O_DIRECT if direct else 0)
  fd = os.open(path, flags)
  try:
    span = (size + PAGE - 1) // PAGE * PAGE if direct else size
    buf = _aligned(span) if direct else bytearray(span)
    got = 0
    while got < span:
      k = os.preadv(fd, [memoryview(buf)[got:span]], got)
      if k <= 0:
        break
      got += k
    return bytes(buf[:min(got, size)])
  finally:
    os.close(fd)


def _grow_worker(path, w, writers, chunk, nchunks, pattern, seed):
  """Writer w: chunks w, w+W, w+2W, ... in ascending order (extends EOF)."""
  fd = os.open(path, os.O_WRONLY)
  try:
    for k in range(w, nchunks, writers):
      _pwrite_all(fd, pattern(seed, k * chunk, chunk), k * chunk)
  finally:
    os.close(fd)


def grow_writers(path, writers, chunk, nchunks, seed, pattern, procs=True):
  """Writers extend one file concurrently; verify every byte afterwards.

  @param path      file to (re)create
  @param writers   number of concurrent writers
  @param chunk     bytes per write
  @param nchunks   total chunks; writer w owns chunks k with k % writers == w
  @param seed      pattern seed
  @param pattern   pattern(seed, off, length) -> bytes
  @param procs     writers are processes (True) or threads (False)
  @return {'size', 'bad': [...]} -- bad is empty when the file is exact
  """
  os.close(os.open(path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o644))
  errs = []
  if procs:
    pids = []
    for w in range(writers):
      pid = os.fork()
      if pid == 0:
        rc = 0
        try:
          _grow_worker(path, w, writers, chunk, nchunks, pattern, seed)
        except BaseException:  # pylint: disable=broad-except
          rc = 1
        os._exit(rc)  # pylint: disable=protected-access
      pids.append(pid)
    for pid in pids:
      _, st = os.waitpid(pid, 0)
      if st != 0:
        errs.append(f'writer pid {pid} status {st}')
  else:
    ths = [threading.Thread(target=_grow_worker,
                            args=(path, w, writers, chunk, nchunks, pattern,
                                  seed)) for w in range(writers)]
    for t in ths:
      t.start()
    for t in ths:
      t.join()
  size = chunk * nchunks
  want = pattern(seed, 0, size)
  st = os.stat(path)
  bad = [{'writer_errors': errs}] if errs else []
  if st.st_size != size:
    bad.append({'size': st.st_size, 'want_size': size})
  for direct in (False, True):
    got = _read_file(path, size, direct)
    for d in _diff(got, want, 0):
      d['direct'] = direct
      bad.append(d)
  return {'size': st.st_size, 'bad': bad}


def _mrf_init(path, c, flags):
  """mmap-rw-fault init(): page 1 = c via O_DIRECT, reopen, map 2 pages."""
  fd = os.open(path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_DIRECT,
               0o666)
  page = _aligned(PAGE)
  page.write(bytes([c]) * PAGE)
  if os.pwritev(fd, [page], PAGE) != PAGE:
    raise OSError(5, 'init pwrite short')
  os.close(fd)
  fd = os.open(path, flags)
  addr = mmap.mmap(fd, 2 * PAGE, flags=mmap.MAP_PRIVATE,
                   prot=mmap.PROT_READ | mmap.PROT_WRITE)
  return fd, addr


def _mrf_done(fd):
  os.fsync(fd)
  os.close(fd)


def mmap_rw_fault(path, opt2=False):
  """xfstests src/mmap-rw-fault.c (generic/647; opt2 = generic/729).

  Reads and writes whose user buffer is a MAP_PRIVATE mapping of the same
  file, so the copy faults pages of the file being read or written, with
  and without O_DIRECT, including an O_DIRECT read of a hole.
  @return {'bad': [...]} naming the failing step
  """
  bad = []
  rd, wr, dio = os.O_RDWR, os.O_RDWR, os.O_RDWR | os.O_DIRECT
  steps = [('pread', 'a', rd, 'r', PAGE), ('pread O_DIRECT', 'b', dio, 'r',
                                           PAGE),
           ('pwrite', 'c', wr, 'w', 0), ('pwrite O_DIRECT', 'd', dio, 'w', 0),
           ('pread O_DIRECT from hole', 'e', dio, 'r', 0)]
  for name, c, flags, kind, off in steps:
    fd, addr = _mrf_init(path, ord(c), flags)
    mv = memoryview(addr)
    if kind == 'r':
      n = os.preadv(fd, [mv[0:PAGE]], off)
    else:
      n = os.pwritev(fd, [mv[PAGE:2 * PAGE]], off)
    want = bytes(PAGE) if off == 0 and kind == 'r' else bytes([ord(c)]) * PAGE
    got = bytes(mv[0:PAGE])
    if n != PAGE or got != want:
      bad.append({'step': name, 'n': n, 'got_head': got[:8].hex(),
                  'want_head': want[:8].hex(),
                  'got_zero': got == bytes(PAGE)})
    mv.release()
    addr.close()
    _mrf_done(fd)
  if opt2:
    fd, addr = _mrf_init(path, ord('f'), dio)
    mv = memoryview(addr)
    n = os.pwritev(fd, [mv[PAGE:2 * PAGE]], PAGE)
    if n != PAGE:
      bad.append({'step': 'pwrite O_DIRECT onto its own page', 'n': n})
    mv.release()
    addr.close()
    _mrf_done(fd)
  os.unlink(path)
  return {'bad': bad}


class _Shared:
  """State shared by dio_vs_readahead's writer and reader threads."""

  def __init__(self):
    self.cv = threading.Condition()
    self.write_pos = 0
    self.read_pos = 0
    self.byte = 0
    self.stop = False
    self.bad = []


def _dra_writer(path, size, secs, sh, rnd):
  """O_DIRECT writer: rewrite the file page by page with a new byte."""
  fd = os.open(path, os.O_DIRECT | os.O_CREAT | os.O_RDWR | os.O_TRUNC,
               0o644)
  buf = _aligned(PAGE)
  t_end = time.monotonic() + secs
  try:
    while time.monotonic() < t_end and not sh.bad:
      with sh.cv:
        sh.cv.wait_for(lambda: sh.read_pos == sh.write_pos or sh.bad)
        sh.byte = (sh.byte + 1) & 0xff
        sh.write_pos = 0
        val = sh.byte
      buf.seek(0)
      buf.write(bytes([val]) * PAGE)
      for off in range(0, size, PAGE):
        if os.pwritev(fd, [buf], off) != PAGE:
          raise OSError(5, f'short dio write at {off}')
        if rnd.random() < 0.25:
          with sh.cv:
            sh.write_pos = off
            sh.cv.notify_all()
  except OSError as e:
    sh.bad.append({'writer_error': str(e)})
  finally:
    with sh.cv:
      sh.stop = True
      sh.cv.notify_all()
    os.close(fd)


def _dra_reader(path, sh):
  """Buffered reader: pages the writer passed must not hold the old byte."""
  fd = os.open(path, os.O_CREAT | os.O_RDONLY, 0o644)
  read_to = 0
  try:
    while True:
      with sh.cv:
        sh.read_pos = read_to
        sh.cv.notify_all()
        sh.cv.wait_for(lambda: sh.read_pos != sh.write_pos or sh.stop)
        if sh.stop:
          return
        read_to = sh.write_pos
        off = sh.read_pos
        old = (sh.byte - 1) & 0xff
      while off < read_to:
        b = os.pread(fd, PAGE, off)
        i = b.find(bytes([old]))
        if len(b) != PAGE or i >= 0:
          with sh.cv:
            sh.bad.append({'off': off + max(i, 0), 'len': len(b),
                           'old_byte': old})
            sh.stop = True
            sh.cv.notify_all()
          return
        off += PAGE
  finally:
    os.close(fd)


def dio_vs_readahead(path, secs, size=8 << 20, seed=0):
  """xfstests aio-dio-invalidate-readahead (generic/209).

  One thread rewrites the file with O_DIRECT, one page at a time, a new
  byte per pass; a buffered reader follows behind it. A page the writer
  already rewrote must never read back with the previous pass's byte
  (readahead pages the direct write did not invalidate).
  @return {'passes', 'bad': [...]}
  """
  import random
  sh = _Shared()
  rnd = random.Random(seed)
  wt = threading.Thread(target=_dra_writer, args=(path, size, secs, sh, rnd))
  # Open the reader on a file that already exists (the writer truncates).
  os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o644))
  rt = threading.Thread(target=_dra_reader, args=(path, sh))
  wt.start()
  rt.start()
  wt.join()
  with sh.cv:
    sh.stop = True
    sh.cv.notify_all()
  rt.join()
  os.unlink(path)
  return {'passes': sh.byte, 'bad': sh.bad}


def _cw_readers(path, size, go):
  """Fork a buffered reader of [0, size) that runs while `go` exists.

  Processes, not threads: the readers must keep the kernel busy filling
  pages while the direct write is in flight.
  @return the child's pid
  """
  pid = os.fork()
  if pid != 0:
    return pid
  try:
    while os.path.exists(go):
      try:
        fd = os.open(path, os.O_RDONLY)
        try:
          os.pread(fd, size, 0)
        finally:
          os.close(fd)
      except OSError:
        pass
  finally:
    os._exit(0)  # pylint: disable=protected-access


def cycle_write(path, secs, size=655360, readers=4):
  """xfstests aio-dio-cycle-write with buffered readers (generic/451).

  Fill the file with 0x55, then alternately rewrite it with 0xaa / 0x55
  via O_DIRECT while `readers` threads keep reading it buffered. After
  every direct write a buffered read and an O_DIRECT read must both return
  exactly what was written.
  @return {'loops', 'bad': [...]}
  """
  bufs = []
  for v in (0x55, 0xaa):
    b = _aligned(size)
    b.write(bytes([v]) * size)
    bufs.append(b)
  fd = os.open(path, os.O_DIRECT | os.O_CREAT | os.O_RDWR, 0o600)
  os.ftruncate(fd, size)
  os.pwritev(fd, [bufs[0]], 0)
  os.fsync(fd)
  os.close(fd)
  go = path + '.go'
  os.close(os.open(go, os.O_CREAT | os.O_WRONLY, 0o644))
  pids = [_cw_readers(path, size, go) for _ in range(readers)]
  bad = []
  loops = 0
  t_end = time.monotonic() + secs
  aio = Aio()
  try:
    while time.monotonic() < t_end and not bad:
      want = bufs[loops % 2]
      fd = os.open(path, os.O_DIRECT | os.O_RDWR)
      try:
        n = aio.pwrite(fd, want, 0)
      finally:
        os.close(fd)
      if n != size:
        bad.append({'loop': loops, 'short_write': n})
        break
      for direct in (False, True):
        for d in _diff(_read_file(path, size, direct), want[:size], 0, 2):
          d.update({'loop': loops, 'direct': direct})
          bad.append(d)
      loops += 1
  finally:
    aio.close()
    os.unlink(go)
    for pid in pids:
      os.waitpid(pid, 0)
  os.unlink(path)
  return {'loops': loops, 'bad': bad}


def _spin_reader(path, size, secs):
  """Fork a process that keeps reading a file through the page cache."""
  pid = os.fork()
  if pid == 0:
    rc = 0
    try:
      fd = os.open(path, os.O_RDONLY)
      t_end = time.monotonic() + secs
      while time.monotonic() < t_end:
        os.pread(fd, size, 0)
    except BaseException:  # pylint: disable=broad-except
      rc = 1
    os._exit(rc)  # pylint: disable=protected-access
  return pid


def reread_own(path, secs, pages=16, readers=3):
  """Overwrite whole pages through the page cache and read each one back,
  while `readers` processes keep reading them. Meant to run while another
  node writes other pages of the file (spin_pages).

  @return {'writes', 'old': pages that came back with old bytes, 'stuck':
           those still old 200 ms later}
  """
  fd = os.open(path, os.O_RDWR)
  pids = [_spin_reader(path, pages * PAGE, secs) for _ in range(readers)]
  old, stuck, gen = [], [], 0
  t_end = time.monotonic() + secs
  while time.monotonic() < t_end and len(stuck) < 5:
    gen += 1
    page = gen % pages
    want = gen.to_bytes(8, 'little') * (PAGE // 8)
    os.pwrite(fd, want, page * PAGE)
    got = os.pread(fd, PAGE, page * PAGE)
    if got == want:
      continue
    old.append([gen, int.from_bytes(got[:8], 'little')])
    time.sleep(0.2)
    got = os.pread(fd, PAGE, page * PAGE)
    if got != want:
      stuck.append([gen, int.from_bytes(got[:8], 'little')])
  os.close(fd)
  errs = [pid for pid in pids if os.waitpid(pid, 0)[1] != 0]
  return {'writes': gen, 'old': old[:5], 'n_old': len(old), 'stuck': stuck,
          'reader_errors': len(errs)}


def spin_pages(path, first, count, secs):
  """Keep overwriting pages [first, first + count). @return the writes made"""
  fd = os.open(path, os.O_RDWR)
  n = 0
  t_end = time.monotonic() + secs
  while time.monotonic() < t_end:
    os.pwrite(fd, bytes([n % 256]) * PAGE, (first + n % count) * PAGE)
    n += 1
  os.close(fd)
  return n


SLOT = 64  # bytes of one record in share_page: 64 to a page


def _slot_bytes(who, gen):
  return (who.to_bytes(4, 'little') + gen.to_bytes(4, 'little')) * (SLOT // 8)


def share_page(path, who, n, secs, pages=2, readers=2, seed=0):
  """Overwrite this node's records of a few pages it shares with n - 1 other
  writers (every n-th record, so each page holds everybody's), reading each
  back at once, while `readers` processes keep the pages in this node's cache.

  @return {'writes', 'last': record -> its last write, 'n_old': reads that
           missed the node's own completed write, 'stuck': those that still
           did 200 ms later}
  """
  mine = list(range(who, pages * PAGE // SLOT, n))
  rng = random.Random(seed * 1000 + who)
  fd = os.open(path, os.O_RDWR)
  pids = [_spin_reader(path, pages * PAGE, secs) for _ in range(readers)]
  last, stuck, n_old, gen = {}, [], 0, 0
  t_end = time.monotonic() + secs
  while time.monotonic() < t_end and len(stuck) < 5:
    gen += 1
    rec = rng.choice(mine)
    want = _slot_bytes(who, gen)
    os.pwrite(fd, want, rec * SLOT)
    last[rec] = gen
    if os.pread(fd, SLOT, rec * SLOT) == want:
      continue
    n_old += 1
    time.sleep(0.2)
    got = os.pread(fd, SLOT, rec * SLOT)
    if got != want:
      stuck.append([rec, gen, got[:8].hex()])
  os.close(fd)
  errs = [pid for pid in pids if os.waitpid(pid, 0)[1] != 0]
  return {'writes': gen, 'last': sorted(last.items()), 'n_old': n_old,
          'stuck': stuck, 'reader_errors': len(errs)}


def share_mapped(path, who, n, secs, pages, by_page=True, readers=2, seed=0):
  """Store this node's records of a file through a shared mapping, msync each,
  and read it back by pread and through the mapping, while n - 1 other nodes
  do the same and `readers` processes keep the pages in this node's cache.

  @param by_page this node has every n-th page to itself; False: every n-th
                 record, so that nodes store into the same pages
  @return as share_page
  """
  slots = PAGE // SLOT
  mine = [r for r in range(pages * slots)
          if (r // slots if by_page else r) % n == who]
  rng = random.Random(seed * 1000 + who)
  fd = os.open(path, os.O_RDWR)
  mm = mmap.mmap(fd, pages * PAGE)
  pids = [_spin_reader(path, pages * PAGE, secs) for _ in range(readers)]
  last, stuck, n_old, gen = {}, [], 0, 0

  def seen(at):
    return os.pread(fd, SLOT, at), mm[at:at + SLOT]
  t_end = time.monotonic() + secs
  while time.monotonic() < t_end and len(stuck) < 5:
    gen += 1
    rec = rng.choice(mine)
    at, want = rec * SLOT, _slot_bytes(who, gen)
    mm[at:at + SLOT] = want
    mm.flush(at // PAGE * PAGE, PAGE)
    last[rec] = gen
    if seen(at) == (want, want):
      continue
    n_old += 1
    time.sleep(0.2)
    got = seen(at)
    if got != (want, want):
      stuck.append([rec, gen, got[0][:8].hex(), got[1][:8].hex()])
  mm.close()
  os.close(fd)
  errs = [pid for pid in pids if os.waitpid(pid, 0)[1] != 0]
  return {'writes': gen, 'last': sorted(last.items()), 'n_old': n_old,
          'stuck': stuck, 'reader_errors': len(errs)}


def check_shared_page(path, last):
  """Compare records with their last writes.

  @param last [[who, record, gen], ...]
  @return those that differ, as [who, record, gen, bytes found]
  """
  with open(path, 'rb') as f:
    data = f.read()
  return [[w, r, g, data[r * SLOT:r * SLOT + 8].hex()] for w, r, g in last
          if data[r * SLOT:(r + 1) * SLOT] != _slot_bytes(w, g)]
