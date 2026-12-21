"""Where do the bimodal live window times come from? Per-op latency inside repeated windows.

    python3 stall_probe.py <composition name> <phase> <windows> <mode> out.jsonl

mode: same    one client process runs every window back to back (put, get, delete)
      settle  same, but waits until the tiers have their free space back between windows (grid)
      child   (internal) run one window in this process and print one JSON line
      spawn   one new client process per window, as e2e.py/step.py do

One JSON line per window: wall, write/read/delete time, the slowest op (kind, index, seconds) and
the number of ops over 100 ms, so a single multi-second stall is told apart from slow throughput.
"""

import json
import os
import random
import subprocess
import sys
import time

import compose
import lifecycle
import workload


def one_window(cte, client, phase, tag_name, seed):
    blob_bytes, n_blobs, reads, kind = workload.PHASES[phase]
    bufs = [workload.payload(kind, blob_bytes, seed, i) for i in range(4)]
    tag = cte.Tag(tag_name)
    ops = []
    t0 = time.perf_counter()
    for i in range(n_blobs):
        a = time.perf_counter()
        tag.PutBlob(f"b{i}", bufs[i % 4])
        ops.append(("put", i, time.perf_counter() - a))
    tw = time.perf_counter() - t0
    rng = random.Random(seed)
    t1 = time.perf_counter()
    for j in range(reads):
        i = rng.randrange(n_blobs)
        a = time.perf_counter()
        tag.GetBlob(f"b{i}", blob_bytes)
        ops.append(("get", j, time.perf_counter() - a))
    tr = time.perf_counter() - t1
    tid = tag.GetTagId()
    t2 = time.perf_counter()
    for i in range(n_blobs):
        a = time.perf_counter()
        client.DelBlob(tid, f"b{i}")
        ops.append(("del", i, time.perf_counter() - a))
    td = time.perf_counter() - t2
    worst = max(ops, key=lambda o: o[2])
    slow = [o for o in ops if o[2] > 0.1]
    return {"wall_s": round(tw + tr, 4), "write_s": round(tw, 4), "read_s": round(tr, 4),
            "del_s": round(td, 4), "worst": [worst[0], worst[1], round(worst[2], 4)],
            "n_slow": len(slow), "slow_s": round(sum(o[2] for o in slow), 4),
            "slow_kinds": sorted({o[0] for o in slow})}


def client():
    sys.path.insert(0, lifecycle.BIN)
    import clio_cte_core_ext as cte
    assert cte.clio_init(cte.RuntimeMode.kClient, False)
    assert cte.initialize_cte(os.environ["CLIO_SERVER_CONF"], cte.PoolQuery.Dynamic())
    return cte, cte.get_cte_client()


def main():
    name, phase, n, mode, out = sys.argv[1:6]
    n = int(n)
    if mode == "child":
        cte, cl = client()
        print(json.dumps(one_window(cte, cl, phase, out, int(sys.argv[6]))), flush=True)
        os._exit(0)          # skip the nanobind leak report at interpreter exit
    c = compose.parse(name) if hasattr(compose, "parse") else None
    if c is None:
        p, ca, ix, z = name.split("-")
        c = {"placement": p, "cache": ca == "cache", "indexer": ix == "idx", "compression": z}
    subprocess.run(["rm", "-rf", lifecycle.ROOT])
    proc, _ = lifecycle.start(c)
    f = open(out, "a")
    try:
        if mode in ("same", "settle"):
            os.environ.update(lifecycle.env_for(c))
            cte, cl = client()
            import measure
            base = measure.tier_remaining(cl) if mode == "settle" else None
            for w in range(n):
                s = measure.settle(cl, base)[0] if base else 0.0
                r = one_window(cte, cl, phase, f"w{w}", w)
                r.update(mode=mode, window=w, settle_s=round(s, 2), comp=name, phase=phase)
                f.write(json.dumps(r) + "\n"); f.flush()
        else:
            for w in range(n):
                t = time.perf_counter()
                p = subprocess.run([sys.executable, os.path.abspath(__file__), name, phase, "1", "child",
                                    f"w{w}", str(w)], env=lifecycle.env_for(c), capture_output=True, text=True)
                lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
                r = json.loads(lines[-1]) if lines else {"error": p.stderr[-500:]}
                err = [l for l in p.stderr.splitlines() if "leaked" not in l]
                r["n_new_alloc"] = sum("Created allocator" in l for l in err)
                r["n_shm_grow"] = sum("[SHM-TRACE] growing" in l for l in err)
                with open(out + f".w{w}.{name}.{phase}.err", "w") as e:
                    e.write("\n".join(err))
                r.update(mode=mode, window=w, comp=name, phase=phase,
                         process_s=round(time.perf_counter() - t, 3))
                f.write(json.dumps(r) + "\n"); f.flush()
    finally:
        lifecycle.stop(proc, c)
    if mode in ("same", "settle"):
        os._exit(0)


if __name__ == "__main__":
    main()
