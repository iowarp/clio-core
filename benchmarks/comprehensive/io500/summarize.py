#!/usr/bin/env python3
"""Tabulate an IO500 campaign (results root holding <system>_<config>/).

Usage: summarize.py <results-root> [--json out.json]
Prints one Markdown table: a row per IO500 phase and score, a column per
case, each cell "value unit (seconds)". Marks phases IO500 flagged INVALID
with '*' (expected when a bounded write phase ends before the stonewall).
"""
import json
import re
import sys
from pathlib import Path

ORDER = ["cliofs_d50n50", "cliofs_d25n25s25h25", "cliofs_d10n50h40",
         "cephfs_nvme", "cephfs_hdd", "daos_nvme", "daos_hdd",
         "orangefs_nvme", "orangefs_hdd", "minio_nvme", "minio_hdd"]
RES = re.compile(r"^\[RESULT\]\s+(\S+)\s+([\d.]+) (\S+) : time ([\d.]+) seconds(.*)$")
SCORE = re.compile(r"^\[SCORE \] Bandwidth ([\d.]+) GiB/s : IOPS ([\d.]+) kiops : TOTAL ([\d.]+)")


def parse(case_dir):
  """Return {phase: (value, unit, seconds, invalid)} and the score tuple."""
  phases, score = {}, None
  out = case_dir / "io500.out"
  if not out.exists():
    return phases, score
  for line in out.read_text(errors="replace").splitlines():
    m = RES.match(line)
    if m:
      phases[m[1]] = (float(m[2]), m[3], float(m[4]), "INVALID" in m[5])
    m = SCORE.match(line)
    if m:
      score = tuple(float(x) for x in m.groups())
  return phases, score


def main():
  root = Path(sys.argv[1])
  cases = [c for c in ORDER if (root / c).is_dir()]
  data = {c: parse(root / c) for c in cases}
  phase_names = []
  for c in cases:
    for p in data[c][0]:
      if p not in phase_names:
        phase_names.append(p)
  print("| phase | " + " | ".join(cases) + " |")
  print("|---|" + "---:|" * len(cases))
  for p in phase_names:
    cells = []
    for c in cases:
      v = data[c][0].get(p)
      cells.append("-" if v is None else
                   f"{v[0]:.3f} {v[1]} ({v[2]:.0f}s){'*' if v[3] else ''}")
    print(f"| {p} | " + " | ".join(cells) + " |")
  for i, name in enumerate(["Bandwidth GiB/s", "IOPS kIOPS", "TOTAL"]):
    print(f"| **{name}** | " + " | ".join(
        "-" if data[c][1] is None else f"**{data[c][1][i]:.3f}**"
        for c in cases) + " |")
  if "--json" in sys.argv:
    Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(
        {c: {"phases": data[c][0], "score": data[c][1]} for c in cases},
        indent=1))


if __name__ == "__main__":
  main()
