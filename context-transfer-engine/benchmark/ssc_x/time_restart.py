"""Time a placement change (runtime restart) against a live module swap, with data in the tiers.
New file (2026-12-19), uses e2e.recompose exactly as the live runs do. Usage: time_restart.py out.jsonl
For N rounds: write one window of PHASE, then recompose to a random composition with the other
placement (restart), write another window, then recompose to a random composition with the same
placement (live swap). SSC_DRAM_GB / SSC_DISK_GB / SSC_DISK_DIR / SSC_SCALE come from the job."""
import json, os, random, sys
import lifecycle
from e2e import recompose, step, parse_comp

out = open(sys.argv[1], "a")
rounds = int(os.environ.get("ROUNDS", "10")); phase = os.environ.get("PHASE", "mt_fit")
rng = random.Random(7)
mods = [f"{c}-{i}-{z}" for c in ("nocache", "cache") for i in ("noidx", "idx") for z in ("none", "lz4", "zstd")]
c = parse_comp("dram-nocache-noidx-none")
proc, t_start = lifecycle.start(c, fresh=True)
out.write(json.dumps({"kind": "first_start", "s": t_start, "dram_gb": os.environ.get("SSC_DRAM_GB")}) + "\n")
seed = 0
for r in range(rounds):
    for kind in ("restart", "swap"):
        seed += 1
        w = step(c, phase, "rt", seed)
        place = c["placement"] if kind == "swap" else ("disk" if c["placement"] == "dram" else "dram")
        new = parse_comp(f"{place}-{rng.choice(mods)}")
        if kind == "swap":
            while new == c:
                new = parse_comp(f"{place}-{rng.choice(mods)}")
        proc, s, mode = recompose(proc, c, new)
        row = {"kind": kind, "mode": mode, "s": round(s, 3), "from": c, "to": new, "round": r,
               "dram_gb": os.environ.get("SSC_DRAM_GB"), "phase": phase,
               "window_s": w.get("wall_s", w.get("window_s"))}
        out.write(json.dumps(row) + "\n"); out.flush(); print(row, flush=True)
        c = new
lifecycle.stop(proc, c)
