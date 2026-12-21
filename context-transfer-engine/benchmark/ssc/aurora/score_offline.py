"""Time-weighted slowdown vs the per-phase best composition and % of decisions within 25% of best.
   score_offline.py <setup tag> <seedlo-seedhi> <label=glob> ...   (grid from results/grid or grid_delta)"""
import json, sys, glob, os
sys.path.insert(0, os.path.expanduser("~/clio-core-ssc/context-transfer-engine/benchmark/ssc"))
os.environ.setdefault("SSC_SCALE", "large")
os.environ.setdefault("GS_CAMPAIGN", "/lus/flare/projects/IOWarp/raznaee/accio/campaign")
import ablate_ssc as A
R = "/lus/flare/projects/IOWarp/raznaee/accio/results"


def grid_of(tag):
    g = f"{R}/grid/grid_{tag}.jsonl"
    return g if os.path.exists(g) else f"{R}/grid_delta/grid_{tag}.jsonl"


def score(tag, lo, hi, pattern):
    cell, best, _ = A.grid_table(grid_of(tag))
    tc = tb = n = w = 0; seeds = set()
    for f in sorted(glob.glob(pattern)):
        for l in open(f):
            r = json.loads(l)
            if not lo <= r["seed"] <= hi: continue
            k = tuple(r["recommended"][a] for a in A.AXES); t = cell[(r["phase"], k)][0]; b = best[r["phase"]][1]
            tc += t; tb += b; n += 1; w += t / b <= 1.25; seeds.add(r["seed"])
    return {"slowdown": tc / tb if tb else None, "within25": w / n if n else None, "n": n, "seeds": len(seeds)}


if __name__ == "__main__":
    tag = sys.argv[1]; lo, hi = map(int, sys.argv[2].split("-"))
    for spec in sys.argv[3:]:
        lab, g = spec.split("=", 1); s = score(tag, lo, hi, g)
        print(f"  {lab:28s} {s['slowdown'] or float('nan'):5.2f}x  {s['within25'] or 0:4.0%}  n={s['n']} seeds={s['seeds']}")
