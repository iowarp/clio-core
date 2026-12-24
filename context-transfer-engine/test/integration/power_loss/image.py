"""Build from a trace_io log what a power loss at one instant could leave.

Model, per file: every write that ended before the file's last finished sync
began is on the device. Of each later write, any subset of its 4 KiB pieces
may be missing, whatever other files were synced. Names (create, rename,
unlink) are kept in order: all up to the last finished sync of anything, then
a prefix of the rest. Every file gets its full length; what is missing in it
reads as it did before the write (zero if never written).
"""
import glob
import os
import random
import struct

HEAD = struct.Struct('<IIQQQQQ')
WRITE, SYNC, TRUNCATE, RENAME, UNLINK, DIRSYNC = range(1, 7)
KEEP_LENGTH = (1 << 64) - 1
PIECE = 4096


def load(prefix):
  """Read the logs of every process of a run.

  @param prefix CLIO_PL_LOG of the run
  @return records (op, ino, off, begin, end, data), by the time they ended
  """
  out = []
  for path in glob.glob(prefix + '.*'):
    with open(path, 'rb') as f:
      while True:
        head = f.read(HEAD.size)
        if len(head) < HEAD.size:
          break
        op, n, _, ino, off, begin, end = HEAD.unpack(head)
        out.append((op, ino, off, begin, end, f.read(n)))
  out.sort(key=lambda r: r[4])
  return out


class Device:
  """The store's files while a trace is replayed up to a crash."""

  def __init__(self, root):
    """@param root directory the trace calls CLIO_PL_DIR"""
    self.root = root
    self.base = {}      # inode -> bytes on the device (bytearray)
    self.length = {}    # inode -> length of the file
    self.pending = {}   # inode -> [(end, offset, data)] not synced
    self.names = {}     # path -> inode, on the device
    self.ops = []       # [(end, op, inode, names)] not known durable
    self.live = {}      # path -> inode, as the running system sees it
    self.ids = {}       # inode number -> inode (a number can be reused)
    self.gone = set()   # inode numbers without a name left

  def apply(self, rec):
    """Advance by one record."""
    op, num, off, begin, end, data = rec
    if num in self.gone and op != UNLINK:  # the number names a new file
      self.gone.discard(num)
      self.ids[num] = (num, end)
    ino = self.ids.setdefault(num, (num, 0))
    self._track(op, off, num, data)
    if op == WRITE:
      self.pending.setdefault(ino, []).append((end, off, data))
      self.length[ino] = max(self.length.get(ino, 0), off + len(data))
    elif op == TRUNCATE:
      if off == KEEP_LENGTH:
        self.length.setdefault(ino, 0)
        self.ops.append((end, 'name', ino, data.decode()))
      else:
        self._truncate(ino, off)
    elif op in (RENAME, UNLINK):
      self.ops.append((end, op, ino, data.decode()))
    else:
      if op == SYNC:
        self._settle(ino, begin)
      while self.ops and self.ops[0][0] <= begin:
        self._name(self.names, self.ops.pop(0))

  def _track(self, op, off, num, data):
    """Follow the names the running system sees, to notice freed inodes."""
    if op == TRUNCATE and off == KEEP_LENGTH:
      self.live[data.decode()] = num
    elif op == UNLINK:
      self.live.pop(data.decode(), None)
      self.gone.add(num)
    elif op == RENAME:
      src, dst = data.decode().split('\n')
      old = self.live.get(dst)
      if old is not None and old != num:
        self.gone.add(old)
      self.live.pop(src, None)
      self.live[dst] = num

  def _truncate(self, ino, size):
    """A length change is taken as durable: shrinking never helps a check."""
    self.length[ino] = size
    b = self.base.get(ino)
    if b is not None and len(b) > size:
      del b[size:]
    self.pending[ino] = [(e, o, d[:max(0, size - o)])
                         for e, o, d in self.pending.get(ino, []) if o < size]

  def _settle(self, ino, begin):
    """Move writes that ended before a sync began to the device."""
    left = []
    for end, off, data in self.pending.get(ino, []):
      if end <= begin:
        self._put(self.base.setdefault(ino, bytearray()), off, data)
      else:
        left.append((end, off, data))
    self.pending[ino] = left

  @staticmethod
  def _put(b, off, data):
    """Write into a bytearray, growing it with zeroes."""
    if len(b) < off:
      b.extend(bytes(off - len(b)))
    b[off:off + len(data)] = data

  def _name(self, names, op):
    """Apply one name change to a path -> inode map."""
    _, kind, ino, text = op
    if kind == 'name':
      names[text] = ino
    elif kind == UNLINK:
      names.pop(text, None)
    else:
      src, dst = text.split('\n')
      names.pop(src, None)
      names[dst] = ino

  def image(self, out, rng, keep=None):
    """Write one possible state of the device.

    @param out directory to fill (stands for the traced one)
    @param rng random.Random
    @param keep chance for a piece to have reached the device (None: chosen
      per file from 0, 0.5 and 1)
    @return {file name: chance used}
    """
    names = dict(self.names)
    cut = len(self.ops) if keep == 1 else rng.randint(0, len(self.ops))
    for op in self.ops[:cut]:
      self._name(names, op)
    used = {}
    for path, ino in names.items():
      rel = os.path.relpath(path, self.root)
      p = keep if keep is not None else rng.choice((0, 0.5, 1))
      used[rel] = p
      dst = os.path.join(out, rel)
      os.makedirs(os.path.dirname(dst), exist_ok=True)
      with open(dst, 'wb') as f:
        f.write(self.base.get(ino, b''))
        for _, off, data in self.pending.get(ino, []):
          for i in range(0, len(data), PIECE):
            if rng.random() < p:
              f.seek(off + i)
              f.write(data[i:i + PIECE])
        f.truncate(self.length.get(ino, 0))
    return used
