"""Slowdown vs the per-phase best composition (declared indexer respected), per controller."""
import json, math, sys, glob, collections, os
sys.path.insert(0, os.path.expanduser("~/clio-core-ssc/context-transfer-engine/benchmark/ssc"))
os.environ.setdefault("SSC_SCALE", "large")
import ablate_ssc as A
O = "/lus/flare/projects/IOWarp/raznaee/accio/results/offline"
WANT = ['v12dg@qwen3:4b', 'ng_v12dg@qwen3:4b', 'const', 'guards', 'rules', 'v12d@qwen3:4b', 'ng_v12d@qwen3:4b', 'v12d@qwen3:8b', 'v10x@qwen3:4b']
for tag in ("a16gp", "a4gp"):
    cell, best, worst = A.grid_table(f"/lus/flare/projects/IOWarp/raznaee/accio/results/grid/grid_{tag}.jsonl")
    default = ("dram", False, False, "none")
    rows = collections.defaultdict(list)
    for f in glob.glob(f"{O}/{tag}_wf_*.jsonl"):
        if "_e12" in f or "_e3_" in f or "smoke" in f: continue
        for l in open(f):
            r = json.loads(l)
            if r["seed"] in range(101, 111): rows[r["variant"]].append(r)
    # default stack and best fixed stack as controllers, over the same windows as const
    wins = [(r["seed"], r["step"], r["phase"]) for r in rows["const"]]
    print(f"\n{tag}: {len(wins)} windows; slowdown vs per-phase best (geomean | time-weighted | within 25% | violations)")
    def report(name, recs):
        s = []; tc = tb = 0; v = 0
        for ph, k in recs:
            t, lost = cell[(ph, k)]
            viol = lost or (k[2] != (A.DECLARED[ph]["searched_later"] == "yes") and not k[2])
            v += viol
            s.append(t / best[ph][1]); tc += t; tb += best[ph][1]
        g = math.exp(sum(map(math.log, s)) / len(s))
        print(f"  {name:22s} {g:5.2f}x | {tc/tb:5.2f}x | {sum(x <= 1.25 for x in s)/len(s):4.0%} | {v}")
    report("default stack", [(ph, default) for _, _, ph in wins])
    report("default + indexer", [(ph, ("dram", False, A.DECLARED[ph]["searched_later"] == "yes", "none")) for _, _, ph in wins])
    for v in WANT:
        if rows.get(v): report(v, [(r["phase"], A.key(r["recommended"])) for r in rows[v]])
