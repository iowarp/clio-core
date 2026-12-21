"""Client process for one controller step: run a phase window and report.

    python3 step.py <phase> <tag_name> <seed>

Prints one JSON line: throughput, the client-side trace summary (what the SSC uses), the
core telemetry summary (cross-check), the sampled compressibility of a blob written in
this window, and the tier state. The window's blobs are then deleted, as if the stream
had been drained, so windows do not accumulate in the tiers.
"""

import json
import os
import sys

import clio_cte_core_ext as cte

import ssc_live
import workload


def main():
    phase, tag_name, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    start = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    assert cte.clio_init(cte.RuntimeMode.kClient, False), "clio_init failed"
    assert cte.initialize_cte(os.environ["CLIO_SERVER_CONF"], cte.PoolQuery.Dynamic()), "initialize_cte failed"
    client = cte.get_cte_client()
    tele = ssc_live.TelemetryWindow(cte, client)
    trace = workload.ClientTrace()
    should_pause = None
    if os.environ.get("SSC_WATERMARK"):
        # capacity watermark (controller reflex): pause the window once free space falls below
        # this fraction of what was free when the window started
        wm = float(os.environ["SSC_WATERMARK"])
        free0 = sum(t["remaining_gb"] for t in ssc_live.tier_state(client).values())
        # each check is a target-stat round trip (~35 ms); a window cannot have used (1 - wm) of the
        # free space before writing that much, so checks start once it has written 10% of it (room
        # for 10x allocation overhead on tiny blobs) instead of every 32 puts from the first put
        blob = workload.PHASES[phase][0]
        arm_bytes = 0.1 * (1 - wm) * free0 * (1 << 30)
        should_pause = lambda i: ((i + 1 - start) * blob >= arm_bytes and
                                  sum(t["remaining_gb"] for t in ssc_live.tier_state(client).values()) < wm * free0)
    tele.start()
    res = workload.run_phase(cte, phase, tag_name, seed=seed, trace=trace, start=start, should_pause=should_pause)
    core = tele.stop()
    if "paused_at" in res:
        # the controller recomposes and resumes the window in a new client; keep the blobs
        print(json.dumps({"result": res, "window": trace.summary(), "core_telemetry": core}), flush=True)
        return
    blob_bytes = workload.PHASES[phase][0]
    try:
        ratio = ssc_live.sample_compressibility(cte.Tag(tag_name), "b0", blob_bytes)
    except RuntimeError:
        ratio = 1.0
    tiers = ssc_live.tier_state(client)
    if os.environ.get("SSC_SEARCH"):
        res.update(search(client, phase, tag_name, seed, os.environ["SSC_SEARCH"]))
    workload.delete_phase(cte, client, phase, tag_name)
    print(json.dumps({"result": res, "window": trace.summary(), "core_telemetry": core, "ratio": ratio,
                      "tiers": ssc_live.tier_state(client), "tiers_before_drain": tiers}), flush=True)


def search(client, phase, tag_name, seed, mode):
    """The later search of a stream declared searchable: one keyword query over the window.
    index: the indexer's BM25 query (it keeps the term index at put time, no blob reads).
    scan: without an index the application reads every blob back and counts the keyword."""
    import time
    blob_bytes, n_blobs, _, kind = workload.PHASES[phase]
    words = workload.payload(kind, blob_bytes, seed, 0).split()
    term = words[len(words) // 2].decode(errors="ignore") if words else "x"
    t0 = time.perf_counter()
    if mode == "index":
        hits = len(client.SemanticSearch(tag_name, ".*", term, 10, cte.PoolQuery.Local()))
    else:
        tag, hits = cte.Tag(tag_name), 0
        for i in range(n_blobs):
            b = tag.GetBlob(f"b{i}", blob_bytes)
            hits += bool(b) and term.encode() in b
    return {"search_s": time.perf_counter() - t0, "search_mode": mode, "search_hits": hits}


if __name__ == "__main__":
    main()
