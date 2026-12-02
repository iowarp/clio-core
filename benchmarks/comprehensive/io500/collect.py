#!/usr/bin/env python3
"""Tabulate a run_all.sh campaign: one column per case, rows for every
IO500 phase and score, the Linux clone, and each WfBench workflow.

Usage: collect.py <results-root> [--json out.json]
Layout: <root>/<system>_<config>_<N>n/{io500,linux,wfc_<name>}/run.log
(io500 also has io500.out). '*' marks an IO500 phase flagged INVALID
(expected when a bounded write phase ends before the stonewall).
"""
import json
import re
import sys
from pathlib import Path

RES = re.compile(r"^\[RESULT\]\s+(\S+)\s+([\d.]+) (\S+) : time ([\d.]+) seconds(.*)$")
SCORE = re.compile(r"^\[SCORE \] Bandwidth ([\d.]+) GiB/s : IOPS ([\d.]+) kiops : TOTAL ([\d.]+)")
KV = re.compile(r"(\w+)=(\S+)")


def io500(d):
  """{row: cell} for one case's io500 directory."""
  rows, out = {}, d / "io500.out"
  if not out.exists():
    return rows
  for line in out.read_text(errors="replace").splitlines():
    m = RES.match(line)
    if m:
      rows[m[1]] = f"{float(m[2]):.3f} {m[3]}{'*' if 'INVALID' in m[5] else ''}"
    m = SCORE.match(line)
    if m:
      rows["SCORE bw GiB/s"], rows["SCORE kIOPS"], rows["SCORE total"] = m.groups()
  return rows


def app(d, key):
  """Last result line carrying key (LINUX / WFCELL) as a dict."""
  log = d / "run.log"
  if not log.exists():
    return None
  lines = [l for l in log.read_text(errors="replace").splitlines() if key in l]
  return dict(KV.findall(lines[-1])) if lines else None


def hang(d):
  """The watchdog's HANG symptom for a cell, or None."""
  log = d / "run.log"
  if not log.exists():
    return None
  h = [l for l in log.read_text(errors="replace").splitlines() if "] HANG " in l]
  return h[-1].split("] HANG ", 1)[1] if h else None


def case_rows(c):
  """Every row of one case directory."""
  rows = {}
  if (c / "io500").is_dir():
    rows.update({f"io500 {k}": v for k, v in io500(c / "io500").items()})
    if hang(c / "io500"):
      rows["io500 status"] = "HANG: " + hang(c / "io500")
  r = app(c / "linux", "LINUX clone_s")
  if r:
    rows["linux clone/status/rm s"] = f"{r['clone_s']}/{r['status_s']}/{r['rm_s']}"
    rows["linux dirty files"] = r["dirty"]
  if hang(c / "linux"):
    rows["linux clone/status/rm s"] = "HANG: " + hang(c / "linux")
  for w in sorted(c.glob("wfc_*")):
    r = app(w, "WFCELL")
    if r:
      name = w.name[4:]
      rows[f"{name} makespan s"] = r.get("makespan_s", "NO_RESULT")
      rows[f"{name} ok/failed"] = f"{r.get('ok', '?')}/{r.get('failed', '?')}"
    if hang(w):
      rows[f"{w.name[4:]} makespan s"] = "HANG: " + hang(w)
  return rows


def main():
  root = Path(sys.argv[1])
  cases = sorted(p for p in root.iterdir() if p.is_dir())
  data = {c.name: case_rows(c) for c in cases}
  keys = []
  for r in data.values():
    keys += [k for k in r if k not in keys]
  print("| | " + " | ".join(data) + " |")
  print("|---" * (len(data) + 1) + "|")
  for k in keys:
    print(f"| {k} | " + " | ".join(data[c].get(k, "") for c in data) + " |")
  if "--json" in sys.argv:
    json.dump(data, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)


if __name__ == "__main__":
  main()
