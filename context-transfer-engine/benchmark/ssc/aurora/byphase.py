import json, math, sys, glob, collections, os
sys.path.insert(0, os.path.expanduser("~/clio-core-ssc/context-transfer-engine/benchmark/ssc"))
import ablate_ssc as A
O = "/lus/flare/projects/IOWarp/raznaee/accio/results/offline"
tag = sys.argv[1]; vs = sys.argv[2].split(",")
cell, best, worst = A.grid_table(f"/lus/flare/projects/IOWarp/raznaee/accio/results/grid/grid_{tag}.jsonl")
rows = collections.defaultdict(list)
for f in glob.glob(f"{O}/{tag}_wf_*.jsonl"):
    if "_e12" in f or "_e3_" in f or "smoke" in f: continue
    for l in open(f):
        r = json.loads(l)
        if r["variant"] in vs: rows[r["variant"]].append(r)
phs = sorted(best)
print(f"{'':22s}" + "".join(f"{p[:10]:>11s}" for p in phs))
print(f"{'best stack':22s}" + "".join(f"{'-'.join(str(x)[:4] for x in best[p][0]):>11s}" for p in phs))
for v in vs:
    by = collections.defaultdict(list); picks = collections.defaultdict(collections.Counter)
    for r in rows[v]:
        k = A.key(r["recommended"]); by[r["phase"]].append(cell[(r["phase"], k)][0] / best[r["phase"]][1])
        picks[r["phase"]]["-".join(str(x)[:4] for x in k)] += 1
    print(f"{v:22s}" + "".join(f"{math.exp(sum(map(math.log, by[p]))/len(by[p])) if by[p] else float('nan'):>10.2f}x" for p in phs))
    worstph = max(phs, key=lambda p: math.exp(sum(map(math.log, by[p]))/len(by[p])) if by[p] else 0)
    print(f"{'':22s} worst {worstph}: picks {picks[worstph].most_common(3)}")
