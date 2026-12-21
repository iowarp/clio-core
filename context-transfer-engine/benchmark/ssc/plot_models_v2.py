"""Model figures for the paper: context vs. model (fig_context) and decision time on GPU vs CPU (fig_cpu_gpu).

    python3 plot_models_v2.py <grid tag> <figure dir> [--final]

Scores offline replays (seeds 101-103) against grid_<tag>.jsonl: time-weighted slowdown vs. the best
composition per window. Without --final every figure is stamped PRELIMINARY with the grid it used, so a
draft cannot pass for a final result. Re-run on the corrected grid for the paper.
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("SSC_SCALE", "large")
import ablate_ssc as A  # noqa: E402

R = "/lus/flare/projects/IOWarp/raznaee/accio/results"
S, C = f"{R}/offline_sophia", f"{R}/offline"
SEEDS = {101, 102, 103}
# validated default palette (dataviz skill), fixed order; color follows the model
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e6e5e0"
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "legend.frameon": False})
COLW = 3.33  # ACM sigconf column width, inches
DFLT = [None]  # default slowdown, set by fig_context and reused by fig_cpu_gpu


def score(tag, files):
    cell, best, _ = A.grid_table(f"{R}/grid/grid_{tag}.jsonl")
    rows = [json.loads(l) for f in files for l in open(f) if l.strip()]
    rows = [r for r in rows if r["seed"] in SEEDS]
    tc = tb = 0.0
    lat = []
    for r in rows:
        tc += cell[(r["phase"], A.key(r["recommended"]))][0]
        tb += best[r["phase"]][1]
        if r.get("latency_s") is not None:
            lat.append(r["latency_s"])
    lat.sort()
    q = lambda f: lat[min(len(lat) - 1, int(f * len(lat)))] if lat else float("nan")
    return {"slow": tc / tb, "n": len(rows), "p50": q(.5), "p90": q(.9), "rows": rows}


def default_slowdown(tag, rows):
    cell, best, _ = A.grid_table(f"{R}/grid/grid_{tag}.jsonl")
    d = A.key({"placement": "dram", "cache": False, "indexer": False, "compression": "none"})
    return sum(cell[(r["phase"], d)][0] for r in rows) / sum(best[r["phase"]][1] for r in rows)


def stamp(fig, tag, final):
    if not final:
        fig.text(0.99, 0.995, f"PRELIMINARY: grid {tag}, seeds 101-103", ha="right", va="top",
                 fontsize=6.5, color="#e34948", fontweight="bold")


def save(fig, figdir, name):
    os.makedirs(figdir, exist_ok=True)
    fig.savefig(os.path.join(figdir, name + ".pdf"))
    fig.savefig(os.path.join(figdir, name + ".png"), dpi=200)
    plt.close(fig)


def sophia(ctx, model, think, suf):
    return f"{S}/a4gp_wf_{ctx}_sophia_{model}{'_think' if think else ''}_{suf}.jsonl"


MODELS = [  # label, color, sophia name, run suffix, contexts measured
    ("gemma-4-31B", BLUE, "google_gemma-4-31B-it", "2x2", ("v13", "none")),
    ("nemotron-3-super\n(120B)", ORANGE, "nvidia_nemotron-3-super-120b", "2x2", ("v13", "none")),
    ("nemotron-3-ultra\n(~500B)", AQUA, "nemotron-3-ultra", "ultra", ("none",)),
]


def fig_context(tag, figdir, final, out):
    """Slowdown per model: SSC on/off x thinking off/on. Identity is in the row labels, not color alone."""
    bars = []  # (group label, row label, color, hatch, result)
    for label, col, name, suf, ctxs in MODELS:
        for ctx in ("v13", "none"):
            for think in (False, True):
                if ctx not in ctxs:
                    continue
                res = score(tag, [sophia(ctx, name, think, suf)])
                row = f"{'SSC' if ctx == 'v13' else 'no SSC'}, think {'on' if think else 'off'}"
                bars.append((label, row, col, "////" if think else None, res, ctx))
    dflt = default_slowdown(tag, bars[0][4]["rows"])
    DFLT[0] = dflt
    fig, ax = plt.subplots(figsize=(COLW, 3.1))
    y, yt, yl, groups = 0, [], [], []
    last = None
    for g, row, col, hatch, res, ctx in bars:
        if g != last:
            if last is not None:
                y += 0.6
            groups.append((g, y))
            last = g
        solid = ctx == "v13"
        ax.barh(y, res["slow"] - 1, left=1, height=0.72, color=col if solid else "white",
                edgecolor=col, linewidth=1.2, hatch=hatch)
        ax.text(res["slow"] + 0.04, y, f"{res['slow']:.2f}×", va="center", fontsize=6.5, color=INK,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        out.append((g.replace("\n", " "), row, res))
        yt.append(y)
        yl.append(row)
        y += 1
    ax.axvline(dflt, color=MUTED, lw=1, ls="--")
    ax.text(dflt + 0.04, -0.75, f"default ({dflt:.2f}×)", ha="left", va="center", fontsize=6.5,
            color=MUTED)
    ax.set_yticks(yt, yl)
    ax.invert_yaxis()
    ax.set_xlim(1, max(b[4]["slow"] for b in bars) + 0.45)
    ax.set_ylim(y - 0.3, -1.2)
    ax.set_xlabel("time-weighted slowdown vs. best setup per window (1 = best)")
    ax.grid(axis="y", visible=False)
    for g, gy in groups:
        ax.text(-0.02, gy - 0.55, g.replace("\n", " "), transform=ax.get_yaxis_transform(), ha="right",
                va="bottom", fontsize=7, fontweight="bold")
    stamp(fig, tag, final)
    save(fig, figdir, "fig_context")
    return dflt


def fig_cpu_gpu(tag, figdir, final, out):
    """Decision time (median, whisker to p90) vs slowdown; filled = GPU (ALCF), hollow = node CPU."""
    B_, A_, L_, R_ = (0, -6), (0, 6), (-7, 0), (5, -6)  # label offsets: below, above, left, below-right
    pts = [  # label, color, marker, gpu?, files, label offset (points), label alignment
        ("gemma-31B", BLUE, "o", True, [sophia("v13", "google_gemma-4-31B-it", False, "2x2")], (-4, -6), "right"),
        ("gemma-31B", BLUE, "o", False, [f"{C}/a4gp_wf_v13_gemma4_31b_s{s}.jsonl" for s in (101, 102, 103)],
         (0, -13), "center"),
        ("nemotron-super", ORANGE, "s", True, [sophia("v13", "nvidia_nemotron-3-super-120b", False, "2x2")],
         (2, 6), "right"),
        ("nemotron-super", ORANGE, "s", False,
         [f"{C}/a4gp_wf_v13_nemotron-3-super_120b_s{s}.jsonl" for s in (101, 102, 103)], A_, "center"),
        ("gemma-26B-A4B", AQUA, "^", False, [f"{C}/a4gp_wf_v13_gemma4_26b-a4b_g4full.jsonl"], B_, "center"),
        ("gemma-31B, think on", BLUE, "o", True, [sophia("v13", "google_gemma-4-31B-it", True, "2x2")],
         (-2, -6), "left"),
        ("nemotron-super, think on", ORANGE, "s", True,
         [sophia("v13", "nvidia_nemotron-3-super-120b", True, "2x2")], L_, "right"),
    ]
    fig, ax = plt.subplots(figsize=(COLW, 2.4))
    for label, col, mk, gpu, files, off, ha in pts:
        res = score(tag, files)
        ax.plot([res["p50"], res["p90"]], [res["slow"]] * 2, color=col, lw=1, alpha=0.6, zorder=2)
        ax.scatter(res["p50"], res["slow"], s=40, marker=mk, color=col if gpu else "white", edgecolor=col,
                   linewidth=1.4, zorder=3)
        where = "GPU" if gpu else "CPU"
        va = "bottom" if off[1] > 0 else ("top" if off[1] < 0 else "center")
        ax.annotate(f"{label}\n{where}" if label.startswith("gemma-26B") else f"{label} {where}", (res["p50"], res["slow"]), xytext=off, textcoords="offset points",
                    fontsize=5.8, color=INK, ha=ha, va=va,
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.8))
        out.append((label, where, res))
    ax.set_xscale("log")
    ax.set_xlabel("decision time, s (marker: median; line: to 90th percentile)")
    ax.set_ylabel("slowdown vs. best")
    ax.set_xlim(0.2, 60)
    ax.set_ylim(1.0, 1.6)
    ax.axhline(DFLT[0], color=MUTED, lw=1, ls="--")
    ax.text(55, DFLT[0] + 0.01, "default", ha="right", va="bottom", fontsize=6.5, color=MUTED)
    ax.text(0.22, 1.59, "filled: ALCF GPU    hollow: node CPU", fontsize=6.5, color=MUTED, va="top")
    stamp(fig, tag, final)
    save(fig, figdir, "fig_cpu_gpu")


def main():
    tag, figdir = sys.argv[1], sys.argv[2]
    final = "--final" in sys.argv
    out = []
    dflt = fig_context(tag, figdir, final, out)
    fig_cpu_gpu(tag, figdir, final, out)
    with open(os.path.join(figdir, "models_summary.md"), "w") as f:
        f.write(f"# Model figures, grid {tag}, seeds 101-103{'' if final else ' (PRELIMINARY)'}\n\n")
        f.write(f"default: {dflt:.2f}x\n\n| model | setting | slowdown | n | median s | p90 s |\n|---|---|---|---|---|---|\n")
        for a, b, r in out:
            f.write(f"| {a} | {b} | {r['slow']:.2f} | {r['n']} | {r['p50']:.1f} | {r['p90']:.1f} |\n")
    print(open(os.path.join(figdir, "models_summary.md")).read())


if __name__ == "__main__":
    main()
