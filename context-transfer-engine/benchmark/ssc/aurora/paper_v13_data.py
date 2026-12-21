"""Numbers behind the v13 paper figures and tables (Aurora). Writes results/paper_v13/data.json.
Run with the harness python (imports ablate_ssc); plot with paper_v13_plots.py."""
import sys, os, json, glob, math, itertools, collections, statistics as st, re
os.environ.setdefault("SSC_SCALE", "large")
sys.path.insert(0, os.path.expanduser("~/clio-core-ssc/context-transfer-engine/benchmark/ssc"))
import ablate_ssc as A
RES = "/lus/flare/projects/IOWarp/raznaee/accio/results"
O, G = f"{RES}/offline", f"{RES}/grid"
SETS = ["a4gp", "a8gp", "a16gp", "a2gp"]
ARMS = ["guards", "none@qwen3:4b", "v12dg@qwen3:4b", "v13@qwen3:4b"]
# v13 + model runs: only the reruns without the decisive override (2026-12-08, *_noov.jsonl); the
# earlier v13 model files had the override and are not used. (v12dg@qwen3:4b runs also had it.)
NOOV = ("v13@qwen3:4b", "v13@qwen3:4b+think")


def load(t, seeds):
    rows = collections.defaultdict(dict)
    for f in glob.glob(f"{O}/{t}_wf_*.jsonl"):
        if "_e12" in f or "_e3_" in f or "smoke" in f:
            continue
        for l in open(f):
            r = json.loads(l)
            if r["variant"] in NOOV and not f.endswith("_noov.jsonl") and "_noov_s" not in f:
                continue
            if r["seed"] in seeds:
                rows[r["variant"]][(r["seed"], r["step"])] = r
    return rows


def stats(pairs, cell, best):
    s = [cell[p][0] / best[p[0]][1] for p in pairs]
    return {"geo": math.exp(sum(map(math.log, s)) / len(s)),
            "time": sum(cell[p][0] for p in pairs) / sum(best[p[0]][1] for p in pairs),
            "acc": sum(x <= 1.25 for x in s) / len(s), "n": len(s)}


out = {"offline": {}, "s1s2": {}, "live": {}}
for t in SETS:
    cell, best, _ = A.grid_table(f"{G}/grid_{t}.jsonl")
    rows = load(t, range(101, 111))
    keys = sorted(rows["guards"])
    phs = [rows["guards"][k]["phase"] for k in keys]
    idx = lambda ph: A.DECLARED[ph]["searched_later"] == "yes"
    res = {"default": stats([(ph, ("dram", False, False, "none")) for ph in phs], cell, best)}
    bf = None
    for pl, ca, co, ix in itertools.product(("dram", "disk"), (True, False), ("none", "lz4", "zstd"), (False, True)):
        pairs = [(ph, (pl, ca, ix or idx(ph), co)) for ph in phs]
        if any(p not in cell or cell[p][1] for p in pairs):
            continue
        tot = sum(cell[p][0] for p in pairs)
        if bf is None or tot < bf[0]:
            bf = (tot, pairs, [pl, ca, ix, co])
    res["fixedbest"] = dict(stats(bf[1], cell, best), stack=bf[2])
    for v in ARMS:
        if len(rows.get(v, {})) == len(keys):
            res[v] = stats([(rows[v][k]["phase"], A.key(rows[v][k]["recommended"])) for k in keys], cell, best)
    out["offline"][t] = res
    # System 1 vs System 2: the windows of seeds 101-103 that have a v13 thinking run
    rows = load(t, (101, 102, 103))
    common = set(rows["v13@qwen3:4b+think"])
    s12 = {}
    for v in ["none@qwen3:4b", "none@qwen3:4b+think", "v13@qwen3:4b", "v13@qwen3:4b+think"]:
        ks = [k for k in common if k in rows[v]]
        if ks:
            s12[v] = dict(stats([(rows[v][k]["phase"], A.key(rows[v][k]["recommended"])) for k in ks], cell, best),
                          lat=st.median(rows[v][k].get("latency_s", 0) for k in ks))
    out["s1s2"][t] = s12
# tokens per decision (calls with an SSC-sized prompt), v13 jobs
tok = collections.defaultdict(list)
for f in glob.glob("/lus/flare/projects/IOWarp/raznaee/accio/logs/off_9182078/tokens_*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["prompt_tokens"] > 300:
            tok[str(r["think"])].append(r)
q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))]
out["tokens"] = {th: {"n": len(rs), "prompt": st.median(x["prompt_tokens"] for x in rs),
                      "out_med": st.median(x["output_tokens"] for x in rs), "out_p90": q([x["output_tokens"] for x in rs], .9),
                      "s_med": st.median(x["total_s"] for x in rs), "s_p90": q([x["total_s"] for x in rs], .9)}
                 for th, rs in tok.items()}
# live v13 runs: per group, arm, schedule the complete runs' totals (s)
for g in ("v13_a4", "v13_a16"):
    d = collections.defaultdict(list)
    for f in glob.glob(f"{RES}/live/{g}/*.jsonl"):
        arm, s, r = re.match(r"(.+)_s(\d+)_r(\d+)\.jsonl", os.path.basename(f)).groups()
        if arm in ("lookup13", "accio13"):      # removed controller / override runs
            continue
        d[f"{arm}|{s}"].append(sum(json.loads(l)["wall_s"] for l in open(f)))
    out["live"][g] = d
json.dump(out, open(f"{RES}/paper_v13/data.json", "w"), indent=1)
print("ok", {t: len(v) for t, v in out["offline"].items()}, out["tokens"])
