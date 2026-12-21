"""Numbers behind the v14 paper (gpt-oss on the ALCF inference service as the main reader; small models
as ablations; non-LLM tuners; DAOS and striped-flare setups). Writes results/paper_v14/data.json.
Run with the harness python (imports ablate_ssc); plot with paper_v14_plots.py.
Every controller is scored on the same windows (seeds 101-110 of the same random schedules)."""
import sys, os, json, glob, math, itertools, collections, statistics as st, re
os.environ.setdefault("SSC_SCALE", "large")
os.environ.setdefault("GS_CAMPAIGN", "/lus/flare/projects/IOWarp/raznaee/accio/campaign")
sys.path.insert(0, os.path.expanduser("~/clio-core-ssc/context-transfer-engine/benchmark/ssc"))
import ablate_ssc as A
RES = "/lus/flare/projects/IOWarp/raznaee/accio/results"
SETS = ["a4gp", "a8gp", "a16gp", "a2gp", "d4gp", "d16gp", "s4gp"]
SENS = ("k1", "k5", "sim2", "sim4")
GO = "sophia:openai/gpt-oss-"


def grid_of(t):
    for g in (f"{RES}/grid/grid_{t}.jsonl", f"{RES}/grid_delta/grid_{t}.jsonl"):
        if os.path.exists(g):
            return g


def label(f, v):
    """Variant label; sensitivity runs (same variant, other k / similarity bound) get a suffix."""
    m = re.search(r"_(%s)\.jsonl$" % "|".join(SENS), f)
    return v + ("|" + m.group(1) if m else "")


def load(t, seeds=range(101, 111)):
    rows = collections.defaultdict(dict)
    files = (glob.glob(f"{RES}/offline/{t}_wf_*.jsonl") + glob.glob(f"{RES}/offline_sophia/{t}_wf_*.jsonl")
             + glob.glob(f"{RES}/offline_baselines/{t}_wf_*.jsonl"))
    for f in files:
        if "_e12" in f or "_e3_" in f or "smoke" in f:
            continue
        for l in open(f):
            r = json.loads(l)
            v = r["variant"]
            # qwen3 v13: only the reruns without the removed override (*_noov*)
            if v.startswith("v13@qwen3") and "_noov" not in f:
                continue
            if r["seed"] in seeds:
                rows[label(f, v)][(r["seed"], r["step"])] = r
    return rows


def stats(pairs, cell, best):
    s = [cell[p][0] / best[p[0]][1] for p in pairs]
    return {"time": sum(cell[p][0] for p in pairs) / sum(best[p[0]][1] for p in pairs),
            "geo": math.exp(sum(map(math.log, s)) / len(s)),
            "acc": sum(x <= 1.25 for x in s) / len(s), "n": len(s)}


def windows(t):
    """The (seed, step, phase) windows of seeds 101-110: from any complete 10-seed run."""
    import e2e, workload
    out = []
    for seed in range(101, 111):
        sched = [ph for item in e2e.random_schedule(seed, phases=workload.WF_PHASES).split(",")
                 for ph in [item.split(":")[0]] * int(item.split(":")[1])]
        out += [(seed, i, ph) for i, ph in enumerate(sched)]
    return out


out = {"offline": {}, "curve": {}, "latency": {}, "best_stack": {}}
for t in SETS:
    g = grid_of(t)
    if not g or sum(1 for _ in open(g)) < 792:
        continue
    cell, best, _ = A.grid_table(g)
    win = windows(t); phs = [ph for _, _, ph in win]
    idx = lambda ph: A.DECLARED[ph]["searched_later"] == "yes"
    res = {"default": stats([(ph, ("dram", False, False, "none")) for ph in phs], cell, best)}   # as in v13
    bf = None
    for pl, ca, co, ix in itertools.product(("dram", "disk"), (True, False), ("none", "lz4", "zstd"), (False, True)):
        pairs = [(ph, (pl, ca, ix or idx(ph), co)) for ph in phs]
        if any(p not in cell or cell[p][1] for p in pairs):
            continue
        tot = sum(cell[p][0] for p in pairs)
        if bf is None or tot < bf[0]:
            bf = (tot, pairs, [pl, ca, ix, co])
    res["fixedbest"] = dict(stats(bf[1], cell, best), stack=bf[2])
    out["best_stack"][t] = {ph: list(best[ph][0]) for ph in best}
    rows = load(t)
    for v, rs in rows.items():
        keys = [(s, i) for s, i, _ in win if (s, i) in rs]
        if len(keys) < 30:
            continue
        res[v] = stats([(rs[k]["phase"], A.key(rs[k]["recommended"])) for k in keys], cell, best)
        res[v]["seeds"] = len({k[0] for k in keys})
    out["offline"][t] = res
    # learning curve: slowdown per window index over the 10 schedules in order (tuners that carry
    # their learning over, and the per-run controllers for reference)
    cur = {}
    for v in ("ucbL", "boL", "ucb", "bo", f"v13@{GO}120b+low", "v13x@qwen3:4b", "guards"):
        rs = rows.get(v)
        if not rs:
            continue
        seq = [cell[(rs[(s, i)]["phase"], A.key(rs[(s, i)]["recommended"]))][0] / best[ph][1]
               for s, i, ph in win if (s, i) in rs]
        cur[v] = seq
    out["curve"][t] = cur

# decision latency and tokens per model (token logs written by s1_bridge.py)
lat = collections.defaultdict(list)
for f in glob.glob(f"{RES}/offline_sophia/tokens_*.jsonl"):
    m = re.search(r"tokens_(\w+?)_(v13x|v13|none)(_k1|_k5|_sim2|_sim4)?_sophia_openai_gpt-oss-(\d+b)_(low|high)", f)
    if not m and re.search(r"tokens_[a-z0-9]+_v13\.jsonl$", f):     # decisions with the full SSC only
        m = re.match(r"(.*)", "first 120b+low run")       # the first run's logs (run_all.sh naming)
        name = "gpt-oss-120b+low"
    elif m and not m.group(3) and m.group(2) == "v13":
        name = f"gpt-oss-{m.group(4)}+{m.group(5)}"
    else:
        m = None
    if m:
        for l in open(f):
            r = json.loads(l)
            lat[name].append(r)
for f in glob.glob("/lus/flare/projects/IOWarp/raznaee/accio/logs/off_9182078/tokens_*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if (r.get("prompt_tokens") or 0) > 300:
            lat["qwen3-4b" + ("+think" if r["think"] else "")].append(r)
q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))]
for k, rs in lat.items():
    ts = [r["total_s"] for r in rs]; ot = [r["output_tokens"] or 0 for r in rs]
    out["latency"][k] = {"n": len(rs), "s_med": st.median(ts), "s_p90": q(ts, .9),
                         "out_med": st.median(ot), "out_p90": q(ot, .9),
                         "prompt_med": st.median(r["prompt_tokens"] or 0 for r in rs)}
os.makedirs(f"{RES}/paper_v14", exist_ok=True)
json.dump(out, open(f"{RES}/paper_v14/data.json", "w"), indent=1)
for t, r in out["offline"].items():
    print(t, {k: round(v["time"], 2) for k, v in r.items()})
print(json.dumps(out["latency"], indent=0)[:1500])
