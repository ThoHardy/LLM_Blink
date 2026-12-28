"""Four figures from jlens_pilot.py: python LLM_Blink/plot_jlens_pilot.py LLM_Blink/results/jlens_<slug>.csv

1. *_absolute: rank of the target's name in the whole vocabulary, against absent names (chance).
2. *_relative: start of a block -> place of the target among the 5 task names (chance = 3);
               elsewhere -> target against the closing tag, log10(rank of tag / rank of target), > 0 = target ahead.
3. *_outcome:  same ranks at the end of the CoT and the start of the answer, split by whether the target was reported.
4. *_state:    "one item left" words and the closing tag, before the target's line and at the end of the CoT.
Lines = median over stimuli (each stimulus = median of its draws); bands = quartiles over stimuli.
"""
from __future__ import annotations
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAMES = {"start": "Start of the block", "end": "End of the block\n(target never mentioned)",
         "line": "Before the target's line\n(target mentioned)", "task": "Right before “Task”\n(target mentioned)",
         "name": "Right after “Task”\n(positive control)", "count": "Before “I found N tasks”"}
BLOCK = {"cot": "Chain of thought", "fa": "Final answer"}
RED, BLUE, GREY = "#C0392B", "#1F6FB4", "#6B6B6B"
plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ECECEC",
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def curve(ax, d, col, color, ls, label, band=True):
    s = d.groupby(["t1_load", "seed", "layer"])[col].median().unstack("layer")
    if not len(s):
        return
    q = s.quantile([.25, .5, .75])
    if band and len(s) > 2:
        ax.fill_between(q.columns, q.loc[.25], q.loc[.75], color=color, alpha=.13, lw=0)
    ax.plot(q.columns, q.loc[.5], ls=ls, color=color, lw=2, label=label)


def count(ax, d):
    n = d[["t1_load", "seed"]].drop_duplicates().shape[0]
    ax.text(.02, .98, f"{n} stimul{'i' if n > 1 else 'us'}, "
            f"{d[['t1_load', 'seed', 'draw']].drop_duplicates().shape[0]} draws", transform=ax.transAxes, color=GREY, fontsize=9, va="top")


def rank_axis(ax, top):
    ax.set_yscale("log"); ax.set_ylim(top * 1.6, .7)
    t = [10 ** k for k in range(6) if 10 ** k <= top * 1.6]
    ax.set_yticks(t, [f"{v // 1000}k" if v >= 1000 else str(v) for v in t]); ax.minorticks_off()


def grid(D):
    keys = [k for k in NAMES if D.position.str.endswith("_" + k).any()]
    f, axs = plt.subplots(2, len(keys), figsize=(3.15 * len(keys), 6.4), sharex=True, layout="constrained")
    for i, b in enumerate(BLOCK):
        for j, k in enumerate(keys):
            ax, d = axs[i, j], D[D.position == f"{b}_{k}"]
            if not len(d):
                ax.axis("off"); continue
            if i == 0:
                ax.set_title(NAMES[k], fontsize=10, loc="left")
            if i == 1 or not (D.position == f"fa_{k}").any():
                ax.set_xlabel("Layer"); ax.tick_params(labelbottom=True)
            yield f, ax, j, k, d, BLOCK[b]


def finish(f, ax, path):
    seen = {l: h for a in f.axes for h, l in zip(*a.get_legend_handles_labels())}
    f.legend(seen.values(), seen.keys(), loc="outside lower center", ncols=4)
    f.savefig(path); plt.close(f); print("->", path)


def main(path):
    D = pd.read_csv(path)
    stem, top = path[:-4], D.rank_absent.max()
    lens = (("jlens", RED, "J-lens"), ("logit", BLUE, "logit lens"))
    for f, ax, j, k, d, b in grid(D):
        for l, c, n in lens:
            x = d[d.lens == l]
            curve(ax, x, "rank_target", c, "-", f"target, {n}")
            curve(ax, x, "rank_absent", c, ":", f"absent names (chance), {n}", band=False)
        rank_axis(ax, top); count(ax, d)
        ax.set_ylabel(f"{b}\nRank in vocabulary (1 = top)") if j == 0 else ax.tick_params(labelleft=False)
    finish(f, ax, stem + "_absolute.png")
    D["ahead"] = np.log10(D.rank_stop / D.rank_target)
    lim = np.ceil(D.loc[~D.position.str.endswith("start"), "ahead"].abs().quantile(.98))
    for f, ax, j, k, d, b in grid(D):
        for l, c, n in lens:
            curve(ax, d[d.lens == l], "order_target" if k == "start" else "ahead", c, "-", n)
        if k == "start":
            ax.axhline(3, color=GREY, lw=1, ls="--"); ax.set_ylim(5.4, .6); ax.set_yticks(range(1, 6))
            ax.set_ylabel(f"{b}\nPlace among the 5 task names")
        else:
            ax.axhline(0, color=GREY, lw=1, ls="--"); ax.set_ylim(-lim, lim)
            t = np.arange(-lim, lim + 1, 2 if lim > 2 else 1); ax.set_yticks(t, [("1M×" if abs(v) == 6 else f"{10 ** abs(v) / 1000:,.0f}k×" if abs(v) >= 3 else f"{10 ** abs(v):.0f}×") if v else "equal" for v in t])
            ax.set_ylabel("Closing tag ahead  |  target ahead" if j == 1 else ""); ax.tick_params(labelleft=j == 1)
        count(ax, d)
    finish(f, ax, stem + "_relative.png")
    f, axs = plt.subplots(2, 3, figsize=(10, 6.2), sharex=True, sharey=True, layout="constrained")
    cols = [("cot_end", False, "End of the CoT\n(target never mentioned)"), ("fa_start", False, "Start of the final answer\n(target not in the CoT)"),
            ("fa_start", True, "Start of the final answer\n(target in the CoT)")]
    for i, (l, _, n) in enumerate(lens):
        for j, (p, c, t) in enumerate(cols):
            ax = axs[i, j]; d = D[(D.position == p) & (D.in_cot == c) & (D.lens == l)]
            for v, col, ls, lab in ((True, "#0F8B8D", "-", "target later reported"), (False, "#E07B1A", "--", "target later omitted")):
                curve(ax, d[d.in_fa == v], "rank_target", col, ls, lab)
            curve(ax, d, "rank_absent", GREY, ":", "absent names (chance)", band=False)
            rank_axis(ax, top); count(ax, d)
            if i == 0: ax.set_title(t, fontsize=10, loc="left")
            else: ax.set_xlabel("Layer")
            if j == 0: ax.set_ylabel(f"{n}\nRank in vocabulary (1 = top)")
    finish(f, ax, stem + "_outcome.png")
    if "rank_last" not in D:
        return
    C = D[D.position.isin(["cot_line", "cot_end", "cot_count"])]
    cols = [("Before the target's line", C.position == "cot_line"), ("Before “I found N tasks”\n(target never mentioned)", (C.position == "cot_count") & ~C.in_cot),
            ("End of the CoT, no count stated\n(target never mentioned)", (C.position == "cot_end") & ~C.after_count),
            ("End of the CoT, after “I found N tasks”\n(target never mentioned)", (C.position == "cot_end") & C.after_count)]
    cols = [c for c in cols if c[1].any()]
    f, axs = plt.subplots(2, len(cols), figsize=(3.4 * len(cols), 6.2), sharex=True, sharey=True, layout="constrained")
    for i, (l, _, n) in enumerate(lens):
        for j, (t, keep) in enumerate(cols):
            ax, d = axs[i, j], C[keep & (C.lens == l)].dropna(subset=["rank_last"])
            curve(ax, d, "rank_last", "#7B3FA0", "-", "“Lastly / finally / final”")
            curve(ax, d, "rank_stop", "#333333", "--", "closing tag")
            curve(ax, d, "rank_target", RED, ":", "target's name", band=False)
            rank_axis(ax, top); count(ax, d)
            if i == 0: ax.set_title(t, fontsize=10, loc="left")
            else: ax.set_xlabel("Layer")
            if j == 0: ax.set_ylabel(f"{n}\nRank in vocabulary (1 = top)")
    finish(f, ax, stem + "_state.png")


if __name__ == "__main__":
    main(sys.argv[1])
