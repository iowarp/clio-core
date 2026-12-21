"""Copy of compet_stellar.py (2026-12-19) for Aurora: the reasoning model is nemotron-3-super with
thinking on, on the ALCF inference service (s1_bridge.sophia_answer); tokens and time are recorded.
Original header:
STELLAR-style offline tuner for I/O stack composition (a competitor; STELLAR, SC'25, tunes Lustre
parameters, so its method is reimplemented here for choosing the stack).

Per application (here: per workflow), as STELLAR does: a large reasoning model (thinking on) reads the
application's I/O trace summary, the node's description and the modules' documentation, proposes one
fixed stack, gets the measured result of a trial run of the application under it, and proposes again,
up to TRIALS trial runs; the final configuration is the best measured one. The target application is
run TRIALS times before production; the result is one fixed stack per workflow.

A trial run of a workflow = its windows over the evaluation schedules (seeds 101-110) under the proposed
stack; each window's time is a random repeat of its grid cell (measurement noise). The indexer follows
the declared requirement (on for searchable phases), as for every controller.

    python3 compet_stellar_nemo.py <node> <dram_gb> <disk_gb> pfs <out.jsonl> [--model nvidia/nemotron-3-super-120b] --grid <grid.jsonl>
Resumable: finished workflows are kept in <out>.state.json.
"""

import argparse
import collections
import json
import os
import random
import re
import time
import urllib.request

import ablate_ssc as A
import e2e
import workload

AXES = ("placement", "cache", "indexer", "compression")
TRIALS = 5
MANUAL = """Storage modules of this runtime (from its documentation):
- placement: "dram" puts data in the node's DRAM tier first; what does not fit spills to the second tier.
  "disk" puts data on the second tier.
- cache: a read cache in front of the stack; reads of cached blobs are served from memory. It adds work
  to every write.
- compression: "none", "lz4" (fast, moderate ratio) or "zstd" (slower, higher ratio). Compressed data
  takes less space in each tier; compressing and decompressing costs CPU time.
- indexer: indexes blobs so data can be searched later; it is required for data that will be searched
  and is set for you."""


def ask(url, model, prompt):
    """Thinking ON on the inference service. Returns (answer, seconds, prompt tokens, output tokens)."""
    import s1_bridge
    os.environ.setdefault("SSC_THINK_TOKENS", "16384")
    text, ptok, otok, sec = s1_bridge.sophia_answer(prompt, model, True)
    return text, sec, ptok, otok


def parse(text):
    m = re.findall(r"\{[^{}]*\}", text)
    for s in reversed(m):
        try:
            d = json.loads(s)
        except json.JSONDecodeError:
            continue
        pl = str(d.get("placement", "")).lower()
        ca = d.get("cache")
        ca = ca if isinstance(ca, bool) else str(ca).lower() in ("true", "enable", "enabled", "yes", "on")
        co = str(d.get("compression", "")).lower()
        if pl in ("dram", "disk") and co in ("none", "lz4", "zstd"):
            return (pl, ca, co)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("node")
    ap.add_argument("dram", type=float)
    ap.add_argument("disk", type=float)
    ap.add_argument("tier", choices=["nvme", "pfs"])
    ap.add_argument("out")
    ap.add_argument("--model", default=os.environ.get("STELLAR_MODEL", "nvidia/nemotron-3-super-120b"))
    ap.add_argument("--grid")
    a = ap.parse_args()
    workload.MEMORY_PHASES, workload.LEAVE_OUT = workload.WF_PHASES, "workflow"
    url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
    grid = a.grid or os.path.join(os.environ["RES"], "grid", f"grid_{a.node}.jsonl")
    cell, best, worst = A.grid_table(grid)
    reps = collections.defaultdict(list)
    for l in open(grid):
        r = json.loads(l)
        reps[(r["phase"], A.key(r["composition"]))].append(1e9 if r.get("failed_puts", 0) else r["wall_s"])
    seeds = range(101, 111)
    sched = {s: [ph for it in e2e.random_schedule(s, phases=workload.WF_PHASES).split(",")
                 for ph in [it.split(":")[0]] * int(it.split(":")[1])] for s in seeds}
    idx = lambda ph: A.DECLARED[ph]["searched_later"] == "yes"
    comp = lambda ph, s: {"placement": s[0], "cache": s[1], "indexer": idx(ph), "compression": s[2]}
    fam = collections.defaultdict(list)
    for ph in workload.WF_PHASES:
        fam[workload.family(ph)].append(ph)
    tier = ("local NVMe SSD" if a.tier == "nvme" else "the Lustre parallel file system (shared, spinning disks)")
    node = (f"Node: {a.dram:g} GB DRAM tier, then a {a.disk:g} GB second tier on {tier}. "
            f"Intel Xeon Max 9470C CPUs. Tiers are empty at the start of each window.")
    state_p = a.out + ".state.json"
    state = json.load(open(state_p)) if os.path.exists(state_p) else {}
    rng = random.Random(7)
    for f, phs in fam.items():
        if f in state:
            continue
        lines = []
        for ph in phs:
            w, r = A.window(ph, 0)
            lines.append(f"- phase {ph}: per window {w['n_put']} writes of {w['mean_put'] // 1024} KB "
                         f"({w['bytes_put'] / 2**30:.2f} GB), {w['n_get']} reads; sampled compressibility "
                         f"{r:.1f}x; searched later: {A.DECLARED[ph]['searched_later']}; latency critical: "
                         f"{A.DECLARED[ph]['latency_critical']}")
        n_win = {ph: sum(s.count(ph) for s in sched.values()) for ph in phs}
        history, log = [], []
        for t in range(TRIALS):
            prompt = (f"You are an HPC I/O performance expert tuning the storage stack for the {f} workflow.\n"
                      f"{node}\n\n{MANUAL}\n\nI/O trace summary of the workflow (Darshan-style):\n"
                      + "\n".join(lines) + "\n\nOne fixed stack is used for the whole workflow. "
                      f"You have {TRIALS} trial runs; after them the best measured stack is kept.\n")
            if history:
                prompt += "Trial runs so far (total I/O time of the workflow's windows, and per phase):\n" + "\n".join(
                    f"- placement={h['stack'][0]}, cache={h['stack'][1]}, compression={h['stack'][2]}: "
                    f"total {h['total']:.1f} s ({', '.join(f'{p} {v:.1f} s' for p, v in h['per_phase'].items())})"
                    for h in history) + "\n"
            prompt += ('Propose the next stack to try (a different one from those tried). Answer with JSON: '
                       '{"placement": "dram"|"disk", "cache": true|false, "compression": "none"|"lz4"|"zstd"}')
            text, lat, ptok, otok = ask(url, a.model, prompt)
            s = parse(text)
            tried = [tuple(h["stack"]) for h in history]
            if s is None or s in tried:
                s = rng.choice([x for x in [(p, c, z) for p in ("dram", "disk") for c in (False, True)
                                            for z in ("none", "lz4", "zstd")] if x not in tried])
            per = {ph: sum(rng.choice(reps[(ph, A.key(comp(ph, s)))]) for _ in range(n_win[ph])) for ph in phs}
            history.append({"stack": list(s), "total": sum(per.values()), "per_phase": per, "latency_s": lat})
            log.append({"trial": t, "stack": s, "latency_s": round(lat, 1), "prompt_tokens": ptok,
                        "output_tokens": otok, "answer": text[-400:]})
            print(f"{time.strftime('%T')} {a.node} {f} trial {t}: {s} total {sum(per.values()):.1f} s ({lat:.0f} s)",
                  flush=True)
        final = min(history, key=lambda h: h["total"])["stack"]
        state[f] = {"final": final, "history": history, "log": log}
        json.dump(state, open(state_p, "w"))
    with open(a.out, "w") as out:
        for s in seeds:
            for i, ph in enumerate(sched[s]):
                st = state[workload.family(ph)]["final"]
                rec = comp(ph, tuple(st))
                score, violation = A.score_of(cell, best, worst, ph, rec)
                out.write(json.dumps({"variant": f"stellar{TRIALS}@{a.model}", "seed": s, "step": i, "phase": ph,
                                      "recommended": rec, "score": round(score, 3), "latency_s": 0.0,
                                      "violation": violation,
                                      "trial_runs_per_workflow": TRIALS}) + "\n")
    print("done", a.out)


if __name__ == "__main__":
    main()
