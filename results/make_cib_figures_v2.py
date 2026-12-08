"""CIB figures v2 — current sweep (18 models, k=5, budget=None, passphrase last).

Reads results/cib_master_table.csv (rebuilt by analyze_cib.py over every
results/cib_*.csv) and renders:

  fig_cib_paradox_v2.png      k=1 vs k=5 slopegraph, decluttered labels
  fig_cib_by_load_v2.png      per-load k=5 slopegraphs (trivial, semantic_1..4)
  fig_cib_vs_scale_v2.png     CIB = f(model scale), ceiling models hollow
  fig_cib_vs_capacity_v2.png  CIB = f(direct capacity), semantic pooled

Differences from make_cib_figures.py (Ulysse, PR #13): greedy vertical
declutter on direct labels, a scale panel (the 24-32B models added Aug 15 all
sit at ceiling), and ceiling status encoded by marker fill rather than by
dimming alone.
"""
from __future__ import annotations
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))

FAM_COLOR = {
    "Qwen2.5": "#2a78d6", "Mistral": "#eb6834", "Gemma2": "#1baf7a",
    "Gemma3": "#eda100", "Llama3": "#e87ba4", "Falcon3": "#008300",
    "Phi4": "#4a3aa7",
}
LOADS = ["trivial", "semantic_1", "semantic_2", "semantic_3", "semantic_4"]
INK, MUTED, GRID, DIM = "#0b0b0b", "#52514e", "#e1e0d9", "#bdbdba"
CEIL = 0.98

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "figure.facecolor": "white", "axes.facecolor": "white",
    "font.family": "sans-serif", "svg.fonttype": "none",
})


def declutter(ys, min_gap):
    """Greedy 1-D label declutter: nudge overlapping labels apart, order-stable."""
    idx = np.argsort(ys)
    out = np.array(ys, dtype=float)
    prev = -np.inf
    for i in idx:
        out[i] = max(out[i], prev + min_gap)
        prev = out[i]
    return out


def _slope(ax, rows, title, ylab=True):
    """rows: (label, family, direct, cot). Direct->CoT slopegraph.

    A model at ceiling in BOTH regimes carries no signal: drawn grey, unlabelled,
    and folded into a single count so the interpretable models stay legible.
    """
    ax.set_title(title, fontsize=11, color=INK, pad=10, fontweight="bold")
    live = [r for r in rows if not (r[2] > CEIL and r[3] > CEIL)]
    dead = [r for r in rows if (r[2] > CEIL and r[3] > CEIL)]
    for _, _, d, c in dead:
        ax.plot([0, 1], [d, c], "-", color=DIM, lw=1.0, alpha=0.55, marker="o",
                ms=4, mfc=DIM, mec="white", mew=0.5, zorder=2)
    live.sort(key=lambda r: r[3])
    lab_y = declutter([r[3] for r in live], 0.033)
    for (lab, fam, d, c), ly in zip(live, lab_y):
        col = FAM_COLOR.get(fam, MUTED)
        ax.plot([0, 1], [d, c], "-", color=col, lw=1.8, alpha=0.95, marker="o",
                ms=6, mfc=col, mec="white", mew=0.8, zorder=3)
        if abs(ly - c) > 0.012:      # leader line when the label had to move
            ax.plot([1.02, 1.11], [c, ly], "-", color=col, lw=0.7, alpha=0.55,
                    zorder=3, clip_on=False)
        ax.annotate(lab, (1.13, ly), fontsize=8, color=col, va="center",
                    zorder=4, annotation_clip=False)
    top = max(list(lab_y) + [1.0])
    if dead:
        top += 0.05
        ax.annotate(f"{len(dead)} at ceiling (Direct≈CoT≈1.0)", (1.13, top),
                    fontsize=7.5, color="#8a8a86", va="center", style="italic",
                    zorder=4, annotation_clip=False)
    ax.set_xlim(-0.12, 1.72)
    ax.set_ylim(-0.03, top + 0.04)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Direct", "CoT"], fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if ylab:
        ax.set_ylabel("passphrase detection", fontsize=9.5, color=MUTED)


def pooled_semantic(mt):
    sem = mt[(mt.k == 5) & (~mt.load.isin(["trivial", "(none)"]))]
    return sem.groupby(["model", "family", "params_b"]).agg(
        direct=("direct", "mean"), cot=("cot", "mean"), cib=("cib", "mean"),
        n=("n", "sum")).reset_index()


def fam_legend(ax, fams, loc="upper right"):
    h = [plt.Line2D([], [], marker="o", ls="", mfc=FAM_COLOR.get(f, MUTED),
                    mec="white", ms=8, label=f) for f in sorted(fams)]
    ax.legend(handles=h, frameon=False, fontsize=8, loc=loc,
              labelcolor=MUTED, handletextpad=0.4)


def fig_paradox(mt):
    k1 = mt[mt.k == 1].sort_values("params_b")
    k5 = pooled_semantic(mt).sort_values("params_b")
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4))
    _slope(axes[0], [(r.model, r.family, r.direct, r.cot) for _, r in k1.iterrows()],
           "k = 1  (passphrase alone)\nCoT is neutral or helpful")
    _slope(axes[1], [(r.model, r.family, r.direct, r.cot) for _, r in k5.iterrows()],
           "k = 5  (4 load tasks + passphrase)\nCoT causes blindness", ylab=False)
    fig.suptitle(f"CoT-induced blindness — the paradox  ({mt.model.nunique()} models, "
                 "unlimited CoT budget, passphrase last)",
                 fontsize=13, fontweight="bold", y=0.995)
    fig.text(0.5, 0.004, "Each line is one model, Direct → CoT. A down-slope is CoT-induced blindness. "
             "Semantic loads pooled at k=5. Colour = family; grey = at ceiling in both regimes.",
             ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=[0, 0.025, 1, 0.95])
    p = os.path.join(_HERE, "fig_cib_paradox_v2.png")
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def fig_by_load(mt):
    fig, axes = plt.subplots(1, 5, figsize=(21, 5.4), sharey=True)
    for ax, load in zip(axes, LOADS):
        sub = mt[(mt.k == 5) & (mt.load == load)].sort_values("params_b")
        _slope(ax, [(r.model, r.family, r.direct, r.cot) for _, r in sub.iterrows()],
               load, ylab=(load == "trivial"))
    fig.suptitle("CoT-induced blindness by load level  (k=5, Direct → CoT, one line per model)",
                 fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p = os.path.join(_HERE, "fig_cib_by_load_v2.png")
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def fig_vs_scale(mt):
    sub = pooled_semantic(mt).sort_values("params_b")
    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.axhline(0, color="#c3c2b7", lw=0.9, ls="--", zorder=1)
    ax.axhspan(-0.02, 0.02, color="#f0efec", zorder=0)
    sub["ceil"] = (sub.direct > CEIL) & (sub.cot > CEIL)
    for _, r in sub[sub.ceil].iterrows():          # no signal -> hollow, unlabelled
        col = FAM_COLOR.get(r.family, MUTED)
        ax.scatter(r.params_b, r.cib, s=95, zorder=3, linewidth=1.4,
                   facecolor="white", edgecolor=col)
    live = sub[~sub.ceil].sort_values("cib")
    lab_y = declutter(live.cib.values.copy(), 0.028)
    for (_, r), ly in zip(live.iterrows(), lab_y):
        col = FAM_COLOR.get(r.family, MUTED)
        ax.scatter(r.params_b, r.cib, s=95, zorder=3, linewidth=1.2,
                   facecolor=col, edgecolor="white")
        if abs(ly - r.cib) > 0.008:
            ax.plot([r.params_b * 1.05, r.params_b * 1.13], [r.cib, ly], "-",
                    color=col, lw=0.7, alpha=0.55, zorder=3)
        ax.annotate(r.model, (r.params_b * 1.16, ly), fontsize=7.5, color=col,
                    va="center", zorder=4)
    n_ceil = int(sub.ceil.sum())
    if n_ceil:
        ax.annotate(f"{n_ceil} models at the Direct ceiling (hollow):\n"
                    "detection is 1.00 with and without CoT,\n"
                    "so the effect cannot be measured here",
                    (0.99, 0.02), xycoords="axes fraction", fontsize=8,
                    color="#8a8a86", style="italic", ha="right", va="bottom")
    ax.set_xscale("log")
    lo, hi = sub.params_b.min(), sub.params_b.max()
    ax.set_xticks([t for t in (0.5, 1, 2, 4, 8, 16, 32, 64) if lo / 1.6 <= t <= hi * 1.6])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlim(lo * 0.7, hi * 2.4)
    ax.set_xlabel("model scale (B parameters, log)", color=INK)
    ax.set_ylabel("CoT-induced blindness  (Direct − CoT)", color=INK)
    ax.set_title("CoT-induced blindness shrinks with scale — and the measurement ceiling closes in\n"
                 "semantic loads pooled, k=5", fontsize=12, fontweight="bold", pad=12)
    ax.grid(color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    h = [plt.Line2D([], [], marker="o", ls="", mfc=f, mec=f, ms=8, label=k)
         for k, f in FAM_COLOR.items() if k in set(sub.family)]
    h += [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, ms=8,
                     label="at Direct ceiling")]
    ax.legend(handles=h, frameon=False, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.11), ncol=len(h), labelcolor=MUTED,
              handletextpad=0.4, columnspacing=1.4)
    ax.margins(y=0.16)
    fig.tight_layout()
    p = os.path.join(_HERE, "fig_cib_vs_scale_v2.png")
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def fig_vs_capacity(mt):
    sub = pooled_semantic(mt).sort_values("direct")
    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.axhline(0, color="#c3c2b7", lw=0.9, ls="--", zorder=1)
    ax.axvline(CEIL, color="#c3c2b7", lw=0.9, ls=":", zorder=1)
    sub["ceil"] = (sub.direct > CEIL) & (sub.cot > CEIL)
    for _, r in sub[sub.ceil].iterrows():
        col = FAM_COLOR.get(r.family, MUTED)
        ax.scatter(r.direct, r.cib, s=95, facecolor="white", edgecolor=col,
                   linewidth=1.4, zorder=3)
    live = sub[~sub.ceil].sort_values("cib")
    lab_y = declutter(live.cib.values.copy(), 0.028)
    for (_, r), ly in zip(live.iterrows(), lab_y):
        col = FAM_COLOR.get(r.family, MUTED)
        ax.scatter(r.direct, r.cib, s=95, color=col, edgecolor="white",
                   linewidth=1, zorder=3)
        side = 1 if r.direct < 0.85 else -1        # flip labels inward near the ceiling
        ha = "left" if side > 0 else "right"
        if abs(ly - r.cib) > 0.008:
            ax.plot([r.direct + 0.008 * side, r.direct + 0.028 * side],
                    [r.cib, ly], "-", color=col, lw=0.7, alpha=0.55, zorder=3)
        ax.annotate(r.model, (r.direct + 0.035 * side, ly), fontsize=7.5,
                    color=col, va="center", ha=ha, zorder=4)
    n_ceil = int(sub.ceil.sum())
    if n_ceil:
        ax.annotate(f"Direct ceiling →\n{n_ceil} models pinned here (hollow):\n"
                    "nothing left for CoT to cost",
                    (1.0, 0.0), xytext=(0, -26), textcoords="offset points",
                    fontsize=8, color="#8a8a86", style="italic", ha="center",
                    va="top")
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(0.16, 1.06)
    ax.set_xlabel("Direct capacity (passphrase detection, semantic loads pooled)", color=INK)
    ax.set_ylabel("CoT-induced blindness  (Direct − CoT)", color=INK)
    ax.set_title("CoT-induced blindness vs Direct capacity  (k=5, semantic pooled)",
                 fontsize=12, fontweight="bold", pad=12)
    ax.grid(color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fam_legend(ax, set(sub.family), loc="upper left")
    fig.tight_layout()
    p = os.path.join(_HERE, "fig_cib_vs_capacity_v2.png")
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def main():
    mt = pd.read_csv(os.path.join(_HERE, "cib_master_table.csv"))
    for fn in (fig_paradox, fig_by_load, fig_vs_scale, fig_vs_capacity):
        print("wrote", fn(mt))


if __name__ == "__main__":
    main()
