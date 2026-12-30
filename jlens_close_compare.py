"""Issue #25 follow-up: is "Lastly" at the end of a block stronger when the target is missing?

Analysis fixed before looking at the data (Thomas's plan, issue #25, 2026-12-30), on the CSVs written by
jlens_pilot.py with the cot_close / fa_close positions (one row per draw at the end of each block):

  MAIN       position fa_close, J-lens, middle layers (gemma3_4b 13-19, qwen2.5_7b 10-16), rank_last
             (best rank over " Lastly", " finally", " final"). One value per stimulus and case: per draw, the
             median over the middle layers; per (stimulus, case), the median over draws. Cases: target missing
             from the answer (in_fa False) vs reported (in_fa True). Paired within stimulus on log10 rank,
             difference missing - reported (negative = "Lastly" ranks better when the target is missing),
             two-sided sign-flip permutation over stimuli (20,000 flips).
  SECONDARY  the same with the logit lens; and at cot_close (in_cot False vs True), separately for draws
             with and without a count line ("I found N tasks"), both lenses.
  SANITY     when the target is missing from the answer, fa_close must equal fa_end (same token, same values);
             same for cot_close vs cot_end.

Usage (from the folder that contains LLM_Blink/):
    python LLM_Blink/jlens_close_compare.py LLM_Blink/results/jlens_close_gemma3_4b.csv 13 19
    python LLM_Blink/jlens_close_compare.py LLM_Blink/results/jlens_close_qwen2.5_7b.csv 10 16
"""
from __future__ import annotations
import sys

import numpy as np
import pandas as pd

N_FLIP = 20000


def per_stimulus(d, lo, hi, case):
    """One log10 rank_last per (stimulus, case): median over middle layers per draw, then median over draws."""
    x = d[d.layer.between(lo, hi)]
    per_draw = x.groupby(["t1_load", "seed", "draw", case]).rank_last.median()
    return np.log10(per_draw.groupby(level=["t1_load", "seed", case]).median()).unstack(case)


def paired(t, seed=0):
    """Missing (False) - present (True), paired over stimuli that have both; sign-flip p (two-sided)."""
    if False not in t or True not in t:
        return dict(n=0)
    both = t.dropna(subset=[False, True])
    dd = (both[False] - both[True]).to_numpy()
    if len(dd) < 2:
        return dict(n=int(len(dd)))
    s = np.random.default_rng(seed).choice([-1, 1], (N_FLIP, len(dd)))
    p = (np.sum(np.abs((s * dd).mean(1)) >= abs(dd.mean()) - 1e-12) + 1) / (N_FLIP + 1)
    return dict(n=int(len(dd)), d=float(dd.mean()), fold=float(10 ** -dd.mean()), p=float(p),
                med_missing=float(10 ** both[False].median()), med_present=float(10 ** both[True].median()),
                n_missing=int(t[False].notna().sum()), n_present=int(t[True].notna().sum()))


def show(name, r):
    if r.get("n", 0) < 2:
        print(f"{name:60s} n = {r.get('n', 0)} paired stimuli: no test")
        return
    print(f"{name:60s} n = {r['n']:3d}  median rank missing {r['med_missing']:9.1f}  present {r['med_present']:9.1f}"
          f"  d(log10) {r['d']:+.3f}  ({r['fold']:.2f}x)  p = {r['p']:.4f}")


def main():
    path, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    d = pd.read_csv(path)
    print(f"{path}: {d[['t1_load', 'seed']].drop_duplicates().shape[0]} stimuli, layers {lo}-{hi}\n")
    # sanity: *_close == *_end where the target is missing
    for blk, case in (("fa", "in_fa"), ("cot", "in_cot")):
        a = d[(d.position == f"{blk}_close") & ~d[case]].set_index(["t1_load", "seed", "draw", "layer", "lens"])
        b = d[d.position == f"{blk}_end"].set_index(["t1_load", "seed", "draw", "layer", "lens"])
        j = a[["rank_last", "rank_target"]].join(b[["rank_last", "rank_target"]], rsuffix="_end", how="inner")
        print(f"SANITY {blk}_close vs {blk}_end (target missing): {len(j)} rows matched of {len(a)} / {len(b)}; "
              f"max |diff| rank_last {np.abs(j.rank_last - j.rank_last_end).max()}, "
              f"rank_target {np.abs(j.rank_target - j.rank_target_end).max()}")
    print()
    fa = d[d.position == "fa_close"]
    show("MAIN      fa_close, J-lens, missing vs reported", paired(per_stimulus(fa[fa.lens == "jlens"], lo, hi, "in_fa")))
    show("secondary fa_close, logit lens", paired(per_stimulus(fa[fa.lens == "logit"], lo, hi, "in_fa")))
    co = d[d.position == "cot_close"]
    for cnt, lab in ((True, "with a count line"), (False, "without a count line")):
        for lens in ("jlens", "logit"):
            x = co[(co.lens == lens) & (co.after_count == cnt)]
            show(f"secondary cot_close, {lens}, {lab}", paired(per_stimulus(x, lo, hi, "in_cot")))


if __name__ == "__main__":
    main()
