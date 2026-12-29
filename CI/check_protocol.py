#!/usr/bin/env python3
"""Fail when a layout that builds share changed and the protocol number did not.

The number is kProtocolVersion in clio_runtime/protocol.h. It covers messages,
task structs and shared memory. CI/protocol.json holds the number and a hash of
every layout it stands for.

  CI/check_protocol.py            check (what CI runs)
  CI/check_protocol.py --update   after raising the number: write the lock
  CI/check_protocol.py --same     the code changed but no layout or meaning
                                  did: write the lock, keep the number
  CI/check_protocol.py --base REF also check that nobody else took the same
                                  number for other layouts: REF is the commit
                                  this one is merged into

Two branches can both raise the number to N. "raised_for" is a hash of all
layouts at the raise, on the line after the number, so git reports a conflict
when the second one is merged. Take the base branch's CI/protocol.json then,
raise the number again and run --update.
"""
import hashlib
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOCK = ROOT / 'CI' / 'protocol.json'
NUMBER = 'context-runtime/include/clio_runtime/protocol.h'
LIGHTBEAM = 'context-transport-primitives/lightbeam/include/clio_ctp/lightbeam/'
# Hashed as a whole, without comments and layout of the text.
WHOLE = [
    'context-runtime/include/clio_runtime/task_archives.h',
    'context-runtime/include/clio_runtime/pool_query.h',
    LIGHTBEAM + 'lightbeam.h',
    LIGHTBEAM + 'shm_mpsc_transport.h',
    LIGHTBEAM + 'shm_transport.h',
    'context-transfer-engine/core/include/clio_cte/core/shm_wtc.h',
    'context-transfer-engine/core/include/clio_cte/core/shm_metadata_cache.h',
]
# Not task headers, but with serialized types: hashed like those.
SERIALIZED = [
    'context-runtime/include/clio_runtime/task.h',
    'context-runtime/include/clio_runtime/types.h',
    'context-runtime/include/clio_runtime/ipc_manager.h',
    'context-runtime/include/clio_runtime/local_task_archives.h',
    'context-transfer-engine/cache_base/include/clio_cte/cache_base/'
    'cache_config.h',
]
# hash_fs packs what its nodes send each other into strings (FsEnc).
PACKED = 'context-transfer-engine/hash_fs'
PACKED_OPS = ('context-transfer-engine/hash_fs/include/clio_cte/hash_fs/'
              'hash_fs_runtime.h')
SKIP = re.compile(r'(^|/)(test|tests|external|fed_test|MOD_NAME)/')


def code(path):
  """The file's text without comments."""
  text = (ROOT / path).read_text(encoding='utf-8')
  text = re.sub(r'/\*.*?\*/', ' ', text, flags=re.S)
  return re.sub(r'//[^\n]*', '', text)


def fields(path):
  """A task header's marked data members and serialization calls, and its
  constants and enums: return codes, flags and modes go over the wire too."""
  text = code(path)
  found = [(m.start(), m.group(0)) for m in re.finditer(
      r'^\s*(?:IN|OUT|INOUT|TEMP)\s[^;]*;', text, re.M)]
  found += [(m.start(), m.group(0)) for m in re.finditer(
      r'\bar\s*\([^;]*;|\bar\.\w+\s*\([^;]*;', text)]
  found += [(m.start(), m.group(0)) for m in re.finditer(
      r'\bconstexpr\s[\w:<> ]*[&*]?\s*\w+(?:\s*=|\()[^;{]*;|'
      r'\benum\s[^;{]*\{[^}]*\}|^#define\s+TASK_\w+(?:.*\\\n)*.*', text, re.M)]
  return '\n'.join(t for _, t in sorted(found))


def git_files(*patterns):
  """@return the tracked files that match, sorted"""
  out = subprocess.run(['git', 'ls-files', *patterns], cwd=ROOT, check=True,
                       capture_output=True, text=True).stdout
  return sorted(out.split())


def packed(path):
  """The calls that pack a message, in order."""
  return '\n'.join(re.findall(
      r'\b(?:e|enc|FsEnc\([^;]*?\))\.[A-Z]\w*\([^;]*;|'
      r'\bEnc\w*\(e,[^;]*;', code(path)))


def layouts():
  """@return {file: hash of its layout}"""
  tasks = [n for n in git_files('*_tasks.h') if not SKIP.search(n)]
  texts = {n: fields(n) for n in tasks + SERIALIZED}
  methods = [n for n in git_files('*/autogen/*_methods.h')
             if not SKIP.search(n)]
  texts.update({n: code(n) for n in WHOLE + methods})
  for name in git_files(f'{PACKED}/include/*.h', f'{PACKED}/src/*.cc'):
    calls = packed(name)
    if name == PACKED_OPS:
      calls += re.search(r'enum FsShardOp[^{]*\{[^}]*\}', code(name)).group(0)
    if calls:
      texts[name] = texts.get(name, '') + calls
  return {n: hashlib.sha256(''.join(t.split()).encode()).hexdigest()[:16]
          for n, t in sorted(texts.items())}


def digest(found):
  """@return one hash for all layouts"""
  return hashlib.sha256(json.dumps(found, sort_keys=True).encode()
                        ).hexdigest()[:16]


def check_base(ref, now):
  """@return 0 unless `ref` has this number for other layouts, or a higher
  one"""
  shown = subprocess.run(['git', 'show', f'{ref}:CI/protocol.json'], cwd=ROOT,
                         capture_output=True, text=True)
  if shown.returncode != 0:
    known = subprocess.run(['git', 'cat-file', '-e', f'{ref}^{{commit}}'],
                           cwd=ROOT, capture_output=True)
    if known.returncode != 0:
      print(f'::error::there is no commit {ref} to compare with')
      return 1
    print(f'{ref} has no protocol number yet')
    return 0
  base = json.loads(shown.stdout)
  if now['number'] > base['number'] or (
      now['number'] == base['number'] and
      now['raised_for'] == base['raised_for']):
    return 0
  print(f'::error file={NUMBER}::the number is {now["number"]}, but {ref} '
        f'already has {base["number"]} for other layouts. Raise '
        f'kProtocolVersion to {base["number"] + 1} and run '
        'CI/check_protocol.py --update')
  return 1


def read_lock():
  """@return the recorded state, None if there is none"""
  if not LOCK.exists():
    return None
  try:
    return json.loads(LOCK.read_text())
  except ValueError:
    sys.exit('CI/protocol.json is not valid. After a merge conflict: take the '
             "base branch's version, raise kProtocolVersion above its number, "
             'and run CI/check_protocol.py --update')


def main():
  number = int(re.search(r'kProtocolVersion = (\d+);', code(NUMBER)).group(1))
  arg = sys.argv[1] if len(sys.argv) > 1 else ''
  old, found = read_lock(), layouts()
  kept = old is not None and old['number'] == number
  now = {'number': number,
         'raised_for': old['raised_for'] if kept else digest(found),
         'layouts': found}
  changed = [] if old is None else sorted(
      n for n in set(old['layouts']) | set(now['layouts'])
      if old['layouts'].get(n) != now['layouts'].get(n))
  if arg in ('--update', '--same'):
    if arg == '--update' and changed and old['number'] == number:
      print(f'The number is still {number}. Raise kProtocolVersion in '
            f'{NUMBER} first, or use --same if no layout changed.')
      return 1
    if arg == '--same' and old is not None and old['number'] != number:
      print(f'The number went from {old["number"]} to {number}: run --update.')
      return 1
    LOCK.write_text(json.dumps(now, indent=1) + '\n')
    return 0
  if arg == '--base' and check_base(sys.argv[2], now) != 0:
    return 1
  if old == now:
    print(f'protocol {number}: {len(now["layouts"])} files as recorded')
    return 0
  for name in changed:
    print(f'::error file={name}::changed since protocol {old["number"]} was '
          'recorded')
  if changed and old['number'] == number:
    print(f'Raise kProtocolVersion in {NUMBER} by one and run '
          'CI/check_protocol.py --update. If neither a layout nor its meaning '
          'changed, run CI/check_protocol.py --same.')
  else:
    print('Run CI/check_protocol.py --update and commit CI/protocol.json.')
  return 1


if __name__ == '__main__':
  sys.exit(main())
