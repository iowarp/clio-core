"""Learned online competitor: a contextual bandit over the stacks (LinUCB), in the spirit of learned
placement such as Sibyl (RL data placement in hybrid storage). One arm per stack (placement x cache x
codec; the indexer follows the declared requirement). The context is the window's trace features, the
same facts the SSC states: block size, writes and reads per window, compressibility, how far the raw
window overflows DRAM, and whether the data is searched later. Each arm keeps a ridge regression of
log(window time) on the context; the controller deploys the arm with the lowest lower confidence bound
and learns from the measured window time (a random repeat of the grid cell). Learning is kept across
the 10 schedules (a recurring campaign, as for Accio's online check); 'cold' restarts per schedule.

    python3 compet_bandit.py <node> <dram_gb> <disk_gb> <out.jsonl>
"""

import argparse
import collections
import json
import math
import os
import random

import numpy as np

import ablate_ssc as A
import e2e
import workload

STACKS = [(p, c, z) for p in ("dram", "disk") for c in (False, True) for z in ("none", "lz4", "zstd")]
ALPHA = 1.0


def features(w, ratio, searched, dram):
    gb = w["bytes_put"] / 2**30
    return np.array([1.0, math.log2(w["mean_put"]), math.log2(w["n_put"]), math.log2(1 + w["n_get"] / w["n_put"]),
                     math.log2(max(ratio, 1.0)), math.log2(max(gb / dram, 0.25)), float(searched)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("node")
    ap.add_argument("dram", type=float)
    ap.add_argument("disk", type=float)
    ap.add_argument("out")
    a = ap.parse_args()
    workload.MEMORY_PHASES, workload.LEAVE_OUT = workload.WF_PHASES, "workflow"
    grid = os.path.join(os.environ["RES"], "grid", f"grid_{a.node}.jsonl")
    cell, best, worst = A.grid_table(grid)
    reps = collections.defaultdict(list)
    for l in open(grid):
        r = json.loads(l)
        reps[(r["phase"], A.key(r["composition"]))].append(1e4 if r.get("failed_puts", 0) else r["wall_s"])
    idx = lambda ph: A.DECLARED[ph]["searched_later"] == "yes"
    comp = lambda ph, s: {"placement": s[0], "cache": s[1], "indexer": idx(ph), "compression": s[2]}
    d = 7
    with open(a.out, "w") as out:
        for variant, warm in (("linucb", True), ("linucb_cold", False)):
            Am = {s: np.eye(d) for s in STACKS}
            bm = {s: np.zeros(d) for s in STACKS}
            for seed in range(101, 111):
                if not warm:
                    Am = {s: np.eye(d) for s in STACKS}
                    bm = {s: np.zeros(d) for s in STACKS}
                rng = random.Random(seed)
                sched = [ph for it in e2e.random_schedule(seed, phases=workload.WF_PHASES).split(",")
                         for ph in [it.split(":")[0]] * int(it.split(":")[1])]
                for i, ph in enumerate(sched):
                    w, ratio = A.window(ph, i)
                    x = features(w, ratio, idx(ph), a.dram)
                    arms = [s for s in STACKS if (ph, A.key(comp(ph, s))) in reps]
                    lcb = {}
                    for s in arms:
                        Ai = np.linalg.inv(Am[s])
                        th = Ai @ bm[s]
                        lcb[s] = float(th @ x - ALPHA * math.sqrt(x @ Ai @ x))
                    s = min(arms, key=lcb.get)
                    t = rng.choice(reps[(ph, A.key(comp(ph, s)))])
                    Am[s] += np.outer(x, x)
                    bm[s] += math.log(t) * x
                    rec = comp(ph, s)
                    score, violation = A.score_of(cell, best, worst, ph, rec)
                    out.write(json.dumps({"variant": variant, "seed": seed, "step": i, "phase": ph,
                                          "recommended": rec, "score": round(score, 3), "latency_s": 0.0,
                                          "violation": violation}) + "\n")
    print("done", a.out)


if __name__ == "__main__":
    main()
