"""Non-LLM online tuners as baselines, replayed on a complete grid exactly like ablate_ssc.py.

Each window the tuner picks a composition, observes that window's wall time (one measured repeat of
the cell, drawn at random), and learns. It knows the phase name (one model per phase, as a per-phase
contextual tuner would) but has no prior measurements: everything it knows it learned live in this
schedule. The declared-indexer gate applies, as for every other controller.

  ucb : UCB1 per phase over the compositions, reward = -log(wall time)
  ucbL, boL : the same, but learning carries over across all seeds in order (a long-running node:
        ~360 windows), to show where exploration pays off
  bo  : Bayesian optimisation per phase: a Gaussian process on the one-hot composition (RBF kernel,
        log wall time) with expected improvement; the first trial is the default stack
Rows are written in ablate_ssc.py's format, so aurora/score_offline.py scores them unchanged.

  python baselines_tuner.py out.jsonl --grid grid_a4gp.jsonl --seeds 101-110 --variants ucb,bo
"""
import argparse, json, math, os, random
from collections import defaultdict

import numpy as np

import ablate_ssc as A
import e2e
import workload
from controller import DECLARED

COMPS = [{"placement": p, "cache": c, "indexer": i, "compression": z}
         for p in ("dram", "disk") for c in (False, True) for i in (False, True) for z in ("none", "lz4", "zstd")]


def feats(c):
    return [c["placement"] == "disk", c["cache"], c["indexer"],
            c["compression"] == "none", c["compression"] == "lz4", c["compression"] == "zstd"]


def allowed(phase):
    need = DECLARED[phase]["searched_later"] == "yes"
    return [c for c in COMPS if c["indexer"] or not need]


class UCB:
    def __init__(self, rng): self.n, self.s, self.rng = defaultdict(int), defaultdict(float), rng

    def pick(self, phase):
        arms = allowed(phase); tot = sum(self.n[(phase, A.key(c))] for c in arms)
        untried = [c for c in arms if self.n[(phase, A.key(c))] == 0]
        if untried:     # default stack first (if allowed), then untried arms in random order
            d = dict(e2e.compose.DEFAULT); d["indexer"] = d["indexer"] or DECLARED[phase]["searched_later"] == "yes"
            return d if d in untried else self.rng.choice(untried)
        return max(arms, key=lambda c: self.s[(phase, A.key(c))] / self.n[(phase, A.key(c))]
                   + math.sqrt(2 * math.log(tot) / self.n[(phase, A.key(c))]))

    def see(self, phase, c, t):
        self.n[(phase, A.key(c))] += 1; self.s[(phase, A.key(c))] += -math.log(t)


class BO:
    def __init__(self, rng): self.obs, self.rng = defaultdict(list), rng

    def pick(self, phase):
        arms = allowed(phase); data = self.obs[phase]
        if not data:
            d = dict(e2e.compose.DEFAULT); d["indexer"] = d["indexer"] or DECLARED[phase]["searched_later"] == "yes"
            return d
        X = np.array([feats(c) for c, _ in data], float); y = np.array([math.log(t) for _, t in data])
        mu0, sd0 = y.mean(), max(y.std(), 0.1); yn = (y - mu0) / sd0
        k = lambda a, b: np.exp(-0.5 * ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1) / 1.0 ** 2)
        K = k(X, X) + 0.05 * np.eye(len(X)); Ki = np.linalg.inv(K)
        Xs = np.array([feats(c) for c in arms], float); ks = k(Xs, X)
        mu = ks @ Ki @ yn; var = np.clip(1.0 - np.einsum("ij,jk,ik->i", ks, Ki, ks), 1e-9, None); sd = np.sqrt(var)
        best = yn.min(); z = (best - mu) / sd
        ei = (best - mu) * 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2))) + sd * np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
        return arms[int(np.argmax(ei))]

    def see(self, phase, c, t):
        self.obs[phase].append((c, t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--grid", required=True)
    ap.add_argument("--seeds", default="101-110"); ap.add_argument("--variants", default="ucb,bo")
    a = ap.parse_args()
    cell, best, worst = A.grid_table(a.grid)
    reps = defaultdict(list)
    for l in open(a.grid):
        r = json.loads(l); reps[(r["phase"], A.key(r["composition"]))].append((r["wall_s"], r.get("failed_puts", 0)))
    worst_t = {ph: w[1] for ph, w in worst.items()}
    lo, hi = map(int, a.seeds.split("-"))
    with open(a.out, "a") as out:
        for v in a.variants.split(","):
            keep = v.endswith("L")
            for seed in range(lo, hi + 1):
                rng = random.Random(seed * 7919 + len(v))
                if not keep or seed == lo:
                    tuner = {"ucb": UCB, "bo": BO}[v.removesuffix("L")](rng)
                tuner.rng = rng
                sched = [ph for item in e2e.random_schedule(seed, phases=workload.WF_PHASES).split(",")
                         for ph in [item.split(":")[0]] * int(item.split(":")[1])]
                for i, ph in enumerate(sched):
                    rec = tuner.pick(ph)
                    t, lost = rng.choice(reps[(ph, A.key(rec))])
                    tuner.see(ph, rec, t if not lost else 3 * worst_t[ph])   # lost writes: a very slow window
                    score, _ = A.score_of(cell, best, worst, ph, rec)
                    b = dict(zip(A.AXES, best[ph][0]))
                    out.write(json.dumps({"variant": v, "seed": seed, "step": i, "phase": ph, "recommended": rec,
                                          "best": b, "score": round(score, 3),
                                          "axis_ok": {ax: rec[ax] == b[ax] for ax in A.AXES},
                                          "answers": {}, "latency_s": 0.0}) + "\n")


if __name__ == "__main__":
    main()
