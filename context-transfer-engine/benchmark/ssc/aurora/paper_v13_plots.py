"""Figures for the v13 paper (Aurora), from results/paper_v13/data.json (paper_v13_data.py).
Colors: the paper's fixed categorical order (paper_plots.py); every series also has its own marker,
fill or hatch, so the figures read in grayscale."""
import json, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = json.load(open("/lus/flare/projects/IOWarp/raznaee/accio/results/paper_v13/data.json"))
OUT = "/home/raznaee/clio-core-ssc/paper/figures/"
BLUE, ORANGE, AQUA, GREEN = "#2a78d6", "#eb6834", "#1baf7a", "#008300"
GRAY, INK, MUTED, GRID = "#8a8985", "#1f1f1e", "#6b6a66", "#e4e3df"
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "lines.linewidth": 1.2})
SETS = [("a4gp", "4 GB"), ("a8gp", "8 GB"), ("a16gp", "16 GB"), ("a2gp", "2 GB (held out)")]

# ---------------------------------------------------------------- Fig: offline, four DRAM sizes
ROWS = [("default", "Default stack", GRAY, "s", "none"),
        ("guards", "Expert rules", GRAY, "^", "none"),
        ("fixedbest", "Best fixed stack (hindsight)", INK, "D", "none"),
        ("none@qwen3:4b", "S1 model, no SSC", AQUA, "o", "none"),
        ("wknn10g", "SSC v12 lookup", GREEN, "v", "none"),
        ("v12dg@qwen3:4b", "SSC v12 + S1 model", BLUE, "v", "none"),
        ("wknn13", "SSC v13 lookup", GREEN, "o", "full"),
        ("v13@qwen3:4b", "SSC v13 + S1 model (Accio)", BLUE, "o", "full")]
fig, axes = plt.subplots(2, 4, figsize=(7.0, 2.9), sharey=True)
for j, (t, name) in enumerate(SETS):
    for i, (metric, xl) in enumerate([("time", "time-weighted slowdown (lower is better)"),
                                       ("acc", "decisions within 25% of best (%)")]):
        ax = axes[i][j]
        for y, (k, lab, c, m, fill) in enumerate(ROWS):
            v = D["offline"][t].get(k)
            if not v:
                continue
            x = v[metric] * (100 if metric == "acc" else 1)
            ax.plot([1 if metric == "time" else 0, x], [y, y], color=GRID, lw=1.0, zorder=1)
            ax.plot(x, y, marker=m, ms=4.5, color=c, mfc=c if fill == "full" else "white", mew=1.2, zorder=3)
            ax.text(x + (0.04 if metric == "time" else 2.5), y, f"{x:.2f}" if metric == "time" else f"{x:.0f}",
                    va="center", fontsize=5.5, color=MUTED)
        ax.set_yticks(range(len(ROWS)), [r[1] for r in ROWS])
        ax.invert_yaxis()
        ax.set_xlim(*( (1.0, 3.35) if metric == "time" else (0, 112)))
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        if i == 0:
            ax.set_title(name, fontweight="bold" if "held" in name else "normal")
        if j == 0:
            ax.set_ylabel("")
        ax.set_xlabel(xl if j == 1 else "")
        if j != 1:
            ax.set_xlabel("")
fig.text(0.62, 0.005, "", ha="center")
fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.8)
fig.savefig(OUT + "fig_aurora_offline.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Fig: System 1 vs System 2, same SSC
PTS = [("none@qwen3:4b", "S1, no SSC", BLUE, "o", False), ("none@qwen3:4b+think", "S2, no SSC", ORANGE, "s", False),
       ("v13@qwen3:4b", "S1 + SSC", BLUE, "o", True), ("v13@qwen3:4b+think", "S2 + SSC", ORANGE, "s", True),
       ("wknn13", "SSC lookup", GREEN, "D", True)]
fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.75), sharey=True)
for ax, (t, name) in zip(axes, SETS):
    for k, lab, c, m, full in PTS:
        v = D["s1s2"][t].get(k)
        if not v:
            continue
        x = max(v["lat"], 0.03)
        ax.plot(x, v["time"], marker=m, ms=5, color=c, mfc=c if full else "white", mew=1.2, ls="none", label=lab)
    ax.set_xscale("log")
    ax.set_xlim(0.02, 40)
    ax.set_xticks([0.03, 0.1, 1, 10], ["0", "0.1", "1", "10"])
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_title(name, fontweight="bold" if "held" in name else "normal")
    ax.set_xlabel("decision time (s, median)")
axes[0].set_ylabel("time-weighted slowdown")
axes[0].legend(loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.1)
fig.tight_layout(pad=0.3, w_pad=0.5)
fig.subplots_adjust(left=0.075)
fig.savefig(OUT + "fig_s1s2.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Fig: live, 16 GB
ARMS = [("oracle", "Oracle", INK, ""), ("fixed-default", "Default", GRAY, ""), ("guards", "Rules", "#b5b4ae", ""),
        ("fixed-best", "Best fixed (hindsight)", "white", "////"), ("lookup13", "SSC v13 lookup", GREEN, ""),
        ("accio13", "SSC v13 + S1 (Accio)", BLUE, "")]
live = D["live"]["v13_a16"]
fig, ax = plt.subplots(figsize=(3.33, 1.7))
w = 0.13
for i, s in enumerate(("301", "302", "303")):
    for j, (a, lab, c, h) in enumerate(ARMS):
        v = live[f"{a}|{s}"]
        x = i + (j - 2.5) * w
        ax.bar(x, st.mean(v), w * 0.9, color=c, hatch=h, edgecolor=INK if c == "white" else c, lw=0.5,
               label=lab if i == 0 else None)
        ax.plot([x, x], [min(v), max(v)], color=INK, lw=0.7)
ax.set_xticks(range(3), ["schedule 301", "schedule 302", "schedule 303"])
ax.set_ylabel("end-to-end time (s)")
ax.grid(axis="y", color=GRID, lw=0.5)
ax.set_axisbelow(True)
ax.legend(ncol=2, frameon=False, loc="upper left", handlelength=1.2, columnspacing=0.8, borderaxespad=0.1)
ax.set_ylim(0, 2700)
fig.tight_layout(pad=0.3)
fig.savefig(OUT + "fig_live16.pdf")
plt.close(fig)
print("ok")
