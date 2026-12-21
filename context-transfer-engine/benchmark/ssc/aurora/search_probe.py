"""Which SemanticSearch call works with the indexer in the chain? Run inside a job (runtime started here)."""
import json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import compose, lifecycle
c = {"placement": "dram", "cache": False, "indexer": True, "compression": "none"}
if len(sys.argv) > 1 and sys.argv[1] == "cache": c["cache"] = True
subprocess.run(["rm", "-rf", lifecycle.ROOT]); proc, _ = lifecycle.start(c)
CHILD = r'''
import os, sys, time, clio_cte_core_ext as cte
assert cte.clio_init(cte.RuntimeMode.kClient, False)
assert cte.initialize_cte(os.environ["CLIO_SERVER_CONF"], cte.PoolQuery.Dynamic())
client = cte.get_cte_client(); mode = sys.argv[1]
if mode == "put":
    tag = cte.Tag("probe_tag")
    for i in range(50): tag.PutBlob(f"b{i}", (b"alpha beta gamma chr7 read%d " % i) * 2000)
    print("PUT ok"); sys.exit(0)
treg, pq = mode.split(":")
q = {"local": cte.PoolQuery.Local(), "dynamic": cte.PoolQuery.Dynamic(), "broadcast": cte.PoolQuery.Broadcast()}[pq]
t = time.perf_counter()
r = client.SemanticSearch(tag_regex=treg, blob_regex=".*", query_text="chr7 gamma", k=10, pool_query=q)
print("RESULT", mode, len(r), round(time.perf_counter() - t, 3))
'''
env = lifecycle.env_for(c)
def run(arg, to=60):
    try:
        r = subprocess.run([sys.executable, "-c", CHILD, arg], env=env, capture_output=True, text=True, timeout=to)
        print(arg, "rc", r.returncode, (r.stdout.strip().splitlines() or [""])[-1], r.stderr.strip()[-300:])
    except subprocess.TimeoutExpired:
        print(arg, "TIMEOUT")
run("put", 120)
for m in ("probe_tag:local", ".*:local", "probe_tag:dynamic", ".*:dynamic", "probe_tag:broadcast"):
    run(m)
lifecycle.stop(proc, c)
print("--- runtime.log tail"); print(open(os.path.join(lifecycle.ROOT, "runtime.log")).read()[-3000:])
