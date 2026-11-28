"""SSC-guided online trial: Accio checks its own choice on the target's windows.

The SSC's choice for a phase (the model's answer, or the lookup's) is the first candidate. The SSC's
evidence then names at most MAXALT runner-ups: per axis, the best other option (codecs restricted to
those that fit), kept if its evidence is within THR x of the axis's best, in order of evidence. The
controller deploys the candidates on successive windows of that phase and measures each window; it
then keeps the fastest. Measurement hiccups only slow a window, so each composition keeps its best
observation, the SSC's choice is measured TOP_OBS times before any alternative, and an alternative
replaces it only if it is more than MARGIN faster.

Frozen before the held-out large-scale setup (4 GB DRAM + parallel FS) was measured; chosen on the
offline grids of the other setups.
"""

import collections

import ssc_v8

AXES = ("placement", "cache", "indexer", "compression")
THR = 10.0
MAXALT = 2
TOP_OBS = 2
MARGIN = 1.15


def key(c):
    return tuple(c[a] for a in AXES)


def candidates(top, w, ratio, declared, tiers, phase, cells, k=3):
    """[top] + up to MAXALT one-axis variations of it that the SSC's evidence does not rule out."""
    ssc_v8.DRAM_GB = tiers["dram"]["remaining_gb"]
    cur = {"blob": w["mean_put"], "n_put": w["n_put"], "n_get": w["n_get"], "ratio": ratio}
    memory = {ph: ssc_v8.phase_facts(ph) for ph in ssc_v8.workload.remembered(phase)}
    nb = ssc_v8.neighbours(cur, memory, k)
    idx = declared["searched_later"] == "yes"
    fit, _, _ = ssc_v8.fits(w, ratio, tiers)
    alts = []
    for axis in ("placement", "cache", "compression"):
        rel = ssc_v8.digest(nb, cells, axis, idx)
        c = {o: x for o, x in rel.items() if axis != "compression" or fit[o]}
        others = sorted((o for o in c if o != top[axis]), key=c.get)
        if others:
            alts.append((c[others[0]] / min(c.values()), axis, others[0]))
    out = [dict(top)]
    for r, axis, o in sorted(alts, key=lambda a: a[0]):
        if r <= THR and len(out) <= MAXALT:
            b = dict(top)
            b[axis] = o
            out.append(b)
    return [c for c in out if (phase, key(c)) in cells]


class Phase:
    """Trial state of one phase: candidates and the measured window times of each."""

    def __init__(self, cands):
        self.cands = cands
        self.obs = collections.defaultdict(list)

    def next(self):
        top = key(self.cands[0])
        for c in self.cands:
            if len(self.obs[key(c)]) < (TOP_OBS if key(c) == top else 1):
                return dict(c)
        alts = [c for c in self.cands[1:] if self.obs[key(c)]]
        if alts:
            b = min(alts, key=lambda c: min(self.obs[key(c)]))
            if min(self.obs[key(b)]) * MARGIN < min(self.obs[top]):
                return dict(b)
        return dict(self.cands[0])

    def observe(self, c, seconds):
        self.obs[key(c)].append(seconds)
