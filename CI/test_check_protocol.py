#!/usr/bin/env python3
"""Tests of check_protocol.py: git repositories with nothing but the files it
reads, in which two branches change layouts."""
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import check_protocol as cp  # noqa: E402

ADMIN = ('context-runtime/modules/admin/include/clio_runtime/admin/'
         'admin_tasks.h')
REPLICATION = ('context-transfer-engine/replication/include/clio_cte/'
               'replication/replication_tasks.h')


class CheckProtocol(unittest.TestCase):

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.root = pathlib.Path(self.tmp.name)
    for name in [*cp.layouts(), cp.NUMBER, 'CI/check_protocol.py',
                 'CI/protocol.json']:
      (self.root / name).parent.mkdir(parents=True, exist_ok=True)
      shutil.copy(cp.ROOT / name, self.root / name)
    self.git('init', '-q', '-b', 'dev')
    self.commit()
    self.start = json.loads((self.root / 'CI/protocol.json').read_text())

  def tearDown(self):
    self.tmp.cleanup()

  def git(self, *args, ok=True):
    """Run git in the repository. @return whether it succeeded"""
    done = subprocess.run(
        ['git', '-c', 'user.name=t', '-c', 'user.email=t@example.com', *args],
        cwd=self.root, capture_output=True, text=True)
    if ok:
      self.assertEqual(done.returncode, 0, done.stderr)
    return done.returncode == 0

  def commit(self):
    self.git('add', '-A')
    self.git('commit', '-q', '-m', 'c')

  def check(self, *args):
    """Run the script. @return (exit code, output)"""
    done = subprocess.run(
        [sys.executable, 'CI/check_protocol.py', *args], cwd=self.root,
        capture_output=True, text=True)
    return done.returncode, done.stdout + done.stderr

  def replace(self, name, old, new):
    path = self.root / name
    text = path.read_text()
    self.assertIn(old, text)
    path.write_text(text.replace(old, new, 1))

  def raise_number(self, by=1):
    n = self.start['number']
    self.replace(cp.NUMBER, f'kProtocolVersion = {n};',
                 f'kProtocolVersion = {n + by};')

  def add_field(self, name):
    path = self.root / name
    path.write_text(path.read_text() + '\nstruct Added {\n'
                    '  IN clio::run::u32 added_;\n};\n')

  def branch(self, name, header):
    """A branch from dev that adds a field and raises the number."""
    self.git('checkout', '-q', '-b', name, 'dev')
    self.add_field(header)
    self.raise_number()
    self.assertEqual(self.check('--update')[0], 0)
    self.commit()
    self.assertEqual(self.check('--base', 'dev')[0], 0)

  def test_unchanged(self):
    self.assertEqual(self.check('--base', 'dev')[0], 0)

  def test_forgotten(self):
    self.add_field(ADMIN)
    self.assertEqual(self.check()[0], 1)
    self.assertEqual(self.check('--update')[0], 1)  # the number is the same

  def test_method_return_code_and_ring_count(self):
    methods = next(n for n in self.start['layouts']
                   if n.endswith('core/autogen/core_methods.h'))
    core = next(n for n in self.start['layouts']
                if n.endswith('cte/core/core_tasks.h'))
    ring = cp.LIGHTBEAM + 'shm_mpsc_transport.h'
    for name, text in [(methods, '\nstatic const int kNew = 99;\n'),
                       (core, '\nstatic constexpr u32 kNewRc = 99;\n'),
                       (ring, '\nstruct NewHeader { int a_; };\n')]:
      path = self.root / name
      before = path.read_text()
      path.write_text(before + text)
      rc, said = self.check()
      self.assertEqual(rc, 1, name)
      self.assertIn(name, said)
      path.write_text(before)
    self.assertEqual(self.check()[0], 0)

  def test_two_branches_take_the_same_number(self):
    self.branch('one', ADMIN)
    self.branch('two', REPLICATION)
    self.git('checkout', '-q', 'dev')
    self.git('merge', '-q', '--no-ff', '-m', 'm', 'one')
    # Git itself must stop the second one.
    self.assertFalse(self.git('merge', '--no-ff', '-m', 'm', 'two', ok=False))
    self.assertIn('protocol.json', subprocess.run(
        ['git', 'diff', '--name-only', '--diff-filter=U'], cwd=self.root,
        capture_output=True, text=True).stdout)
    self.assertIn('conflict', self.check()[1])
    # Resolved in the wrong way: the second branch's file as it is.
    self.git('checkout', '--theirs', 'CI/protocol.json')
    self.assertEqual(self.check('--same')[0], 0)
    self.commit()
    self.assertEqual(self.check()[0], 0)
    self.assertEqual(self.check('--base', 'HEAD^1')[0], 1)
    # In the right way: raise once more.
    self.git('checkout', '-q', 'HEAD^1', '--', 'CI/protocol.json')
    self.replace(cp.NUMBER, f'= {self.start["number"] + 1};',
                 f'= {self.start["number"] + 2};')
    self.assertEqual(self.check('--same')[0], 1)
    self.assertEqual(self.check('--update')[0], 0)
    self.commit()
    self.assertEqual(self.check('--base', 'HEAD^1^1')[0], 0)

  def test_same_needs_no_raise(self):
    self.add_field(ADMIN)
    self.assertEqual(self.check('--same')[0], 0)
    self.assertEqual(self.check('--base', 'dev')[0], 0)

  def test_base_without_or_unknown(self):
    self.git('rm', '-q', '--cached', 'CI/protocol.json')
    self.git('commit', '-q', '-m', 'before the number')
    self.assertEqual(self.check('--base', 'HEAD')[0], 0)
    self.assertEqual(self.check('--base', 'nowhere')[0], 1)


if __name__ == '__main__':
  unittest.main()
