#!/usr/bin/env python3
"""Fail when a layout that builds share changed and the protocol number did not.

The number is kProtocolVersion in clio_runtime/protocol.h. It covers messages,
task structs and shared memory. CI/protocol.lock holds the number and a hash of
every layout it stands for.

  CI/check_protocol.py            check (what CI runs)
  CI/check_protocol.py --update   after raising the number: write the lock
  CI/check_protocol.py --same     the code changed but no layout or meaning
                                  did: write the lock, keep the number
"""
import hashlib
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOCK = ROOT / 'CI' / 'protocol.lock'
NUMBER = 'context-runtime/include/clio_runtime/protocol.h'
# Hashed as a whole, without comments and layout of the text.
WHOLE = [
    'context-runtime/include/clio_runtime/task_archives.h',
    'context-runtime/include/clio_runtime/pool_query.h',
    'context-transport-primitives/lightbeam/include/clio_ctp/lightbeam/'
    'lightbeam.h',
    'context-transfer-engine/core/include/clio_cte/core/shm_wtc.h',
    'context-transfer-engine/core/include/clio_cte/core/shm_metadata_cache.h',
]
SKIP = re.compile(r'(^|/)(test|tests|external|fed_test|MOD_NAME)/')


def code(path):
  """The file's text without comments."""
  text = (ROOT / path).read_text(encoding='utf-8')
  text = re.sub(r'/\*.*?\*/', ' ', text, flags=re.S)
  return re.sub(r'//[^\n]*', '', text)


def fields(path):
  """The marked data members and the serialization calls of a task header."""
  text = code(path)
  found = [(m.start(), m.group(0)) for m in re.finditer(
      r'^\s*(?:IN|OUT|INOUT|TEMP)\s[^;]*;', text, re.M)]
  found += [(m.start(), m.group(0)) for m in re.finditer(
      r'\bar\s*\([^;]*;|\bar\.\w+\s*\([^;]*;', text)]
  return '\n'.join(t for _, t in sorted(found))


def layouts():
  """@return {file: hash of its layout}"""
  names = subprocess.run(['git', 'ls-files', '*_tasks.h'], cwd=ROOT,
                         check=True, capture_output=True, text=True).stdout
  tasks = [n for n in names.split() if not SKIP.search(n)]
  tasks.append('context-runtime/include/clio_runtime/task.h')
  texts = {n: fields(n) for n in tasks}
  texts.update({n: code(n) for n in WHOLE})
  return {n: hashlib.sha256(''.join(t.split()).encode()).hexdigest()[:16]
          for n, t in sorted(texts.items())}


def main():
  number = int(re.search(r'kProtocolVersion = (\d+);', code(NUMBER)).group(1))
  now = {'number': number, 'layouts': layouts()}
  arg = sys.argv[1] if len(sys.argv) > 1 else ''
  old = json.loads(LOCK.read_text()) if LOCK.exists() else None
  changed = [] if old is None else sorted(
      n for n in set(old['layouts']) | set(now['layouts'])
      if old['layouts'].get(n) != now['layouts'].get(n))
  if arg in ('--update', '--same'):
    if arg == '--update' and changed and old['number'] == number:
      print(f'The number is still {number}. Raise kProtocolVersion in '
            f'{NUMBER} first, or use --same if no layout changed.')
      return 1
    LOCK.write_text(json.dumps(now, indent=1) + '\n')
    return 0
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
    print('Run CI/check_protocol.py --update and commit CI/protocol.lock.')
  return 1


if __name__ == '__main__':
  sys.exit(main())
