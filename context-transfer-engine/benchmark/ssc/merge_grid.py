"""Merge re-measured grid cells into a copy of an old grid (the old file is never changed).

    python3 merge_grid.py <tag> [<tag> ...]      e.g. a4gp a8gp a16gp a2gp

For each tag, reads grid/grid_<tag>.jsonl and grid/parts_<tag>ix/<setup>__<phase>.jsonl and writes
grid/grid_<tag>_v2.jsonl: every (phase, composition) cell that was re-measured takes only its new
rows; the rest keep their old rows. Prints, per phase, how many cells are still old, so a result
scored on a partial merge can say what it rests on.
"""
import collections, glob, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("SSC_SCALE", "large")
import ablate_ssc as A  # noqa: E402

G = "/lus/flare/projects/IOWarp/raznaee/accio/results/grid"


def merge(tag):
    old = [json.loads(l) for l in open(f"{G}/grid_{tag}.jsonl") if l.strip()]
    new = [json.loads(l) for f in sorted(glob.glob(f"{G}/parts_{tag}ix/*.jsonl")) for l in open(f) if l.strip()]
    cell = lambda r: (r["phase"], A.key(r["composition"]))
    fresh = {cell(r) for r in new}
    rows = [r for r in old if cell(r) not in fresh] + new
    out = f"{G}/grid_{tag}_v2.jsonl"
    with open(out + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(out + ".tmp", out)
    old_cells = collections.Counter(p for p, k in {cell(r) for r in old} - fresh)
    allc = collections.Counter(p for p, k in {cell(r) for r in rows})
    print(f"{tag}: {len(fresh)} new cells, {len(rows)} rows -> {out}")
    for p in sorted(allc):
        if old_cells[p]:
            print(f"   {p}: {old_cells[p]} of {allc[p]} cells still old")


if __name__ == "__main__":
    for t in sys.argv[1:]:
        merge(t)
