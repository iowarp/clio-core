"""Motivation heatmap (fig:motivation) and best-composition table (tab:best) from the Aurora grids.
Usage: python3 plot_heatmap.py <grid jsonl pattern with {tag}> <figdir> <tabdir> [--final]
e.g.   python3 plot_heatmap.py ../../results/grid/grid_{tag}_final.jsonl ../../paper/figures ../../paper/tables
Each panel: one DRAM size; columns = the 11 WfCommons phases; rows = the 12 compositions that meet the
phase's declared indexer need (placement / cache / codec); colour = time / the phase's best (log scale,
capped at 10x); dot = best; hatched = writes lost."""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from ablate_ssc import grid_table
from controller import DECLARED

PAT, FIG, TAB = sys.argv[1], sys.argv[2], sys.argv[3]
FINAL = "--final" in sys.argv
GRIDS = [("a2gp", "2 GB"), ("a4gp", "4 GB"), ("a8gp", "8 GB"), ("a16gp", "16 GB")]
PH = [("mt_project", "Montage project"), ("mt_fit", "Montage fit"), ("ep_fastq", "Epigen. reads"),
      ("ep_map", "Epigen. align.*"), ("kg_vcf", "1000G VCF"), ("kg_indiv", "1000G indiv."),
      ("cy_season", "Cycles season"), ("sk_realign", "SoyKB realign"), ("sk_gvcf", "SoyKB gVCF*"),
      ("sg_decon", "Seismic decon."), ("sra_fastq", "SRA reads")]
ROWS = [(p, c, z) for p in ("dram", "disk") for c in (False, True) for z in ("none", "lz4", "zstd")]
RLAB = [f"{'D' if p == 'dram' else 'L'}{'+c' if c else ''} {z}" for p, c, z in ROWS]
STEPS = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CMAP = LinearSegmentedColormap.from_list("seq", ["#f4f8fd"] + STEPS)
NORM = LogNorm(1, 10)
plt.rcParams.update({"font.size": 7, "font.family": "serif", "pdf.fonttype": 42, "axes.linewidth": 0.5})

fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.75), sharey=True)
table = {}
for ax, (tag, lab) in zip(axes, GRIDS):
    cell, best, worst = grid_table(PAT.format(tag=tag))
    M = np.full((len(ROWS), len(PH)), np.nan); lost = []
    for j, (ph, _) in enumerate(PH):
        idx = DECLARED[ph]["searched_later"] == "yes"
        b = best[ph][1]
        for i, (p, c, z) in enumerate(ROWS):
            t, l = cell.get((ph, (p, c, idx, z)), (np.nan, 0))
            if l: lost.append((i, j))
            else: M[i, j] = max(1.0, min(10.0, t / b))
        bi = ROWS.index((best[ph][0][0], best[ph][0][1], best[ph][0][3]))
        ax.plot(j, bi, "o", ms=3.2, mfc="#111111", mec="#ffffff", mew=.6, zorder=5)
        table[(tag, ph)] = (best[ph][0], worst[ph][1] / b)
    im = ax.imshow(M, cmap=CMAP, norm=NORM, aspect="auto")
    for i, j in lost:
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc="#e6e6e6", ec="#ffffff", lw=.6, hatch="////"))
    ax.set_xticks(range(len(PH))); ax.set_xticklabels([n for _, n in PH], rotation=90, fontsize=6)
    ax.set_yticks(range(len(ROWS))); ax.set_yticklabels(RLAB, fontsize=6)
    ax.set_xticks(np.arange(-.5, len(PH)), minor=True); ax.set_yticks(np.arange(-.5, len(ROWS)), minor=True)
    ax.grid(which="minor", color="#ffffff", lw=.8); ax.tick_params(which="both", length=0)
    ax.axhline(5.5, color="#555555", lw=.6)
    ax.set_title(f"{lab} DRAM", fontsize=7)
cb = fig.colorbar(im, ax=axes, fraction=.025, pad=.01, ticks=[1, 1.5, 2, 3, 5, 10])
cb.ax.set_yticklabels(["1 (best)", "1.5", "2", "3", "5", "$\\geq$10"], fontsize=6); cb.outline.set_linewidth(.4)
cb.set_label("time / best composition", fontsize=6)
if not FINAL:
    fig.text(0.99, 1.0, "PRELIMINARY: pre-re-measure grids", ha="right", va="bottom", fontsize=6.5,
             color="#e34948", fontweight="bold")
os.makedirs(FIG, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"fig_motivation_aurora.{ext}"), bbox_inches="tight", dpi=200)

# tab:best: best composition per phase and DRAM size, and worst/best
def short(k):
    p, c, i, z = k
    return f"{'D' if p == 'dram' else 'L'}{'+c' if c else ''}{'' if z == 'none' else '/' + z}"
os.makedirs(TAB, exist_ok=True)
with open(os.path.join(TAB, "best_aurora.tex"), "w") as f:
    f.write("\\begin{tabular}{l" + "r" * len(GRIDS) + "r}\n\\toprule\nPhase & " +
            " & ".join(l for _, l in GRIDS) + " & worst/best\\\\\n\\midrule\n")
    for ph, n in PH:
        ws = [table[(t, ph)][1] for t, _ in GRIDS]
        f.write(f"{n.rstrip('*')} & " + " & ".join(short(table[(t, ph)][0]) for t, _ in GRIDS) +
                f" & {min(ws):.1f}--{max(ws):.1f}$\\times$\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
print("worst/best range over all phases and sizes: %.1f-%.1f" % (
    min(v[1] for v in table.values()), max(v[1] for v in table.values())))
changes = sum(len({table[(t, ph)][0] for t, _ in GRIDS}) > 1 for ph, _ in PH)
print("phases whose best composition changes across DRAM sizes:", changes)
