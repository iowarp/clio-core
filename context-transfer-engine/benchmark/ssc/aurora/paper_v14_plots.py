"""Figures for the v14 paper, from results/paper_v14/data.json (paper_v14_data.py).
Fixed categorical order (paper_plots.py palette); every series also has its own marker or fill, so the
figures read in grayscale. Column width 3.4 in, full width 7.0 in (ACM sigconf)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = json.load(open("/lus/flare/projects/IOWarp/raznaee/accio/results/paper_v14/data.json"))
OUT = "/home/raznaee/clio-core-ssc/paper/figures/"
BLUE, ORANGE, AQUA, GREEN = "#2a78d6", "#eb6834", "#1baf7a", "#008300"
GRAY, INK, MUTED, GRID = "#8a8985", "#1f1f1e", "#6b6a66", "#e4e3df"
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "lines.linewidth": 1.2, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
NAMES = {"a4gp": "Flare, 4 GB", "a8gp": "Flare, 8 GB", "a16gp": "Flare, 16 GB", "a2gp": "Flare, 2 GB (held out)",
         "s4gp": "Flare x8 stripes, 4 GB", "d4gp": "DAOS, 4 GB", "d16gp": "DAOS, 16 GB"}
SETS = [t for t in NAMES if t in D["offline"]]
G120, G20 = "sophia:openai/gpt-oss-120b", "sophia:openai/gpt-oss-20b"
CLIP = 4.0          # slowdowns past this are drawn at the axis edge with their value


def save(fig, name):
    fig.savefig(OUT + name + ".pdf"); fig.savefig(OUT + name + ".png", dpi=200); plt.close(fig)


# ---------------------------------------------------------------- Fig: offline, every storage setup
ROWS = [("default", "Default stack", GRAY, "s", False),
        ("guards", "Default + declared indexer", GRAY, "^", False),
        ("fixedbest", "Best fixed stack (hindsight)", INK, "D", False),
        ("ucb", "UCB bandit (online)", AQUA, "v", False),
        ("bo", "Bayesian opt. (online)", AQUA, "o", False),
        (f"none@{G120}+high", "gpt-oss-120b, reasoning, no SSC", ORANGE, "s", False),
        (f"none@{G120}+low", "gpt-oss-120b, no SSC", ORANGE, "o", False),
        (f"v13@{G120}+low", "Accio (gpt-oss-120b + SSC)", BLUE, "o", True)]
n = len(SETS); cols = min(n, 4); rws = (n + cols - 1) // cols
fig, axes = plt.subplots(rws, cols, figsize=(7.0, 1.55 * rws + 0.35), sharey=True, squeeze=False)
for j, t in enumerate(SETS):
    ax = axes[j // cols][j % cols]; off = D["offline"][t]
    for y, (k, lab, c, m, full) in enumerate(ROWS):
        v = off.get(k)
        if not v:
            continue
        x = v["time"]; xd = min(x, CLIP)
        ax.plot([1, xd], [y, y], color=GRID, lw=1.0, zorder=1)
        ax.plot(xd, y, marker=m, ms=4.5, color=c, mfc=c if full else "white", mew=1.2, zorder=3,
                clip_on=False)
        ax.text(xd + 0.13, y, f"{x:.2f}" + ("" if x <= CLIP else " →"), va="center", fontsize=5.5,
                color=MUTED)
    ax.set_yticks(range(len(ROWS)), [r[1] for r in ROWS]); ax.invert_yaxis()
    ax.set_xlim(1.0, CLIP + 0.6); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_title(NAMES[t], fontweight="bold" if "held" in NAMES[t] else "normal")
for j in range(n, rws * cols):
    axes[j // cols][j % cols].axis("off")
fig.supxlabel("time-weighted slowdown vs. per-phase best composition (lower is better)", fontsize=7, y=0.0)
fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.8)
save(fig, "fig_offline_v14")

# ---------------------------------------------------------------- Fig: learning curve vs online tuners
CUR = [("ucbL", "UCB bandit", AQUA, (0, (1, 1))), ("boL", "Bayesian opt.", AQUA, "-"),
       ("guards", "Default + declared indexer", GRAY, (0, (4, 2))), (f"v13@{G120}+low", "Accio", BLUE, "-")]
cs = [t for t in SETS if D["curve"].get(t)][:4]
fig, axes = plt.subplots(1, len(cs), figsize=(7.0, 1.7), sharey=True, squeeze=False)
W = 36   # one schedule is ~36 windows: a rolling mean over one schedule
for ax, t in zip(axes[0], cs):
    for k, lab, c, ls in CUR:
        s = D["curve"][t].get(k)
        if not s:
            continue
        r = [sum(s[max(0, i - W + 1):i + 1]) / len(s[max(0, i - W + 1):i + 1]) for i in range(len(s))]
        ax.plot(range(len(r)), r, color=c, ls=ls, lw=1.6 if k.startswith("v13") else 1.1, label=lab)
    ax.set_yscale("log"); ax.set_ylim(0.9, 30); ax.set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True); ax.set_title(NAMES[t])
    ax.set_xlabel("window (10 schedules in a row)")
axes[0][0].set_ylabel("slowdown, rolling mean")
h, l = axes[0][0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=4, frameon=False, handlelength=2.2)
fig.tight_layout(pad=0.3, w_pad=0.6)
save(fig, "fig_learning")

# ---------------------------------------------------------------- Fig: model x context ablation
MODELS = [("qwen3:4b", "qwen3-4B (CPU)", "qwen3-4b"), ("qwen3:4b+think", "qwen3-4B + think (CPU)†", "qwen3-4b+think"),
          (f"{G20}+low", "gpt-oss-20b", "gpt-oss-20b+low"),
          (f"{G120}+high", "gpt-oss-120b, high reasoning", "gpt-oss-120b+high"),
          (f"{G120}+low", "gpt-oss-120b", "gpt-oss-120b+low")]
CTX = [("none", "no SSC", "white", "s"), ("v13x", "SSC, no experience", "#bcd6f3", "^"),
       ("v13", "full SSC", BLUE, "o")]
FL = [t for t in ("a4gp", "a8gp", "a16gp", "a2gp") if t in D["offline"]]
fig, ax = plt.subplots(figsize=(3.4, 1.9))
for y, (m, lab, _) in enumerate(MODELS):
    for ctx, cl, fc, mk in CTX:
        vals = [D["offline"][t].get(f"{ctx}@{m}") for t in FL]
        if not all(vals) or any(v.get("seeds", 10) < (3 if "think" in m else 10) for v in vals):
            continue
        x = sum(v["time"] for v in vals) / len(vals)
        ax.plot(min(x, CLIP), y, marker=mk, ms=5, mfc=fc, mec=BLUE if ctx != "none" else ORANGE, mew=1.1,
                ls="none", label=cl if y == len(MODELS) - 1 else None, clip_on=False)
        if x > CLIP:
            ax.text(CLIP - 0.05, y - 0.32, f"{x:.1f}→", fontsize=5.5, color=MUTED, ha="right")
ax.set_yticks(range(len(MODELS)), [m[1] for m in MODELS]); ax.invert_yaxis()
ax.set_xlim(1.0, CLIP); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.set_xlabel("slowdown, mean over the four flare setups († 3 seeds)")
h, l = ax.get_legend_handles_labels()
ax.legend(h, l, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, handletextpad=0.1,
          columnspacing=0.8)
fig.tight_layout(pad=0.3)
save(fig, "fig_models")

# ---------------------------------------------------------------- Fig: decision time vs quality
PTS = [("qwen3-4b", "v13x@qwen3:4b", "qwen3-4B, SSC w/o exp. (CPU)", AQUA, "^"),
       ("qwen3-4b+think", "v13@qwen3:4b+think", "qwen3-4B + think (CPU, 3 seeds)", ORANGE, "s"),
       ("gpt-oss-20b+low", f"v13@{G20}+low", "gpt-oss-20b", BLUE, "v"),
       ("gpt-oss-120b+high", f"v13@{G120}+high", "gpt-oss-120b, high", ORANGE, "D"),
       ("gpt-oss-120b+low", f"v13@{G120}+low", "gpt-oss-120b (Accio)", BLUE, "o")]
fig, ax = plt.subplots(figsize=(3.4, 1.7))
for lk, ok, lab, c, mk in PTS:
    L = D["latency"].get(lk); vals = [D["offline"][t].get(ok) for t in FL]
    if not L or not all(vals):
        continue
    x = sum(v["time"] for v in vals) / len(vals)
    ax.errorbar(L["s_med"], x, xerr=[[0], [L["s_p90"] - L["s_med"]]], fmt=mk, ms=5, color=c, mfc=c,
                ecolor=GRID, elinewidth=1, capsize=0, label=lab)
ax.margins(x=0.1, y=0.18); ax.set_xscale("log"); ax.set_xlabel("decision time, median (bar: to p90), s"); ax.set_ylabel("slowdown (mean, flare)")
ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=5.8, handletextpad=0.2)
fig.set_size_inches(3.4, 1.7); fig.tight_layout(pad=0.3)
save(fig, "fig_cost")
print("figures:", SETS)
