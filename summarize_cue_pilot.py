"""Summarise an attentional-cue pilot (issue #21) against the no-cue baseline and log it.

Usage (from the folder that contains LLM_Blink/):
    python LLM_Blink/summarize_cue_pilot.py LLM_Blink/results/pilot_cue_<tag>_<slug>.csv \
        --baseline LLM_Blink/results/scale_<slug>.csv [--tag TAG] [--skip-seeds N]

Draws: not truncated; cot draws also need a <Thinking> block (analysis_rules).
Per load, then MATH (mean of the non-trivial loads within each seed), cue vs
baseline on the seeds and loads present in both files:
    direct, cot  share of draws reporting the target (flags P/E/N)
    rel          relative blink = (direct - cot) / direct
    access       share of cot draws with the target in <Thinking>
    t1, len      load accuracy and CoT length (characters) in cot
    d_rel        rel(cue) - rel(baseline); negative = the cue reduces the blink
    ci           95 % bootstrap over seeds; p = permutation test that swaps the
                 two conditions within seeds (two-sided). Approximate when the
                 two files have different numbers of draws per trial.
PROMISING = the whole CI of the MATH row is below 0: a screening label, to be
confirmed on seeds the pilot did not use (--skip-seeds 30 on the full run).
"""
from __future__ import annotations
import argparse, datetime, os, re, sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
from LLM_Blink.analysis_rules import trial_rate              # noqa: E402
from LLM_Blink.summarize_order_pilot import excerpts         # noqa: E402

MAX_WORDS = 20
NAMES_TARGET = re.compile(r"\b(copy\w*|paste\w*|passphrase\w*|phrase\w*|words?)\b", re.I)
METRICS = {"rep": "report_bits", "access": "access_bits", "t1": "t1_per", "len": "cot_len_per"}
COLS = ["direct", "cot", "access", "t1", "len"]


def trial_table(df, skip=0):
    """One row per (load, seed): direct report and cot report/access/t1/length."""
    d = df.reset_index(drop=True)
    for m, col in METRICS.items():
        d[m] = trial_rate(d, col, require_thinking=True)
    d["seed"] = d.seed.astype(int) // 1000     # seed index: probe_pilot._seed adds a per-load offset < 1000
    d = d[d.seed >= skip]
    w = d.pivot_table(index=["t1_load", "seed"], columns="regime", values=list(METRICS))
    if ("rep", "direct") not in w or ("rep", "cot") not in w:
        raise SystemExit("both regimes (cot and direct) are needed for the relative blink")
    out = pd.DataFrame({"direct": w[("rep", "direct")], "cot": w[("rep", "cot")],
                        "access": w[("access", "cot")], "t1": w[("t1", "cot")],
                        "len": w[("len", "cot")]})
    return out.dropna(subset=["direct", "cot"])


def rel(direct, cot):
    direct, cot = np.asarray(direct, float), np.asarray(cot, float)
    return np.divide(direct - cot, direct, out=np.full(np.shape(direct), np.nan), where=direct > 0)


def compare(c, b, n_boot=10000, n_perm=20000, seed=0):
    """d_rel, CI and p from paired per-seed (direct, cot) arrays of the cue and the baseline."""
    A = np.stack([b, c], axis=1)               # seeds x {baseline, cue} x {direct, cot}
    diff = lambda m: rel(m[..., 1, 0], m[..., 1, 1]) - rel(m[..., 0, 0], m[..., 0, 1])
    rng, n = np.random.default_rng(seed), len(A)
    obs = float(diff(A.mean(0)))
    boot = diff(A[rng.integers(0, n, (n_boot, n))].mean(1))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    s = (rng.random((n_perm, n)) < .5)[..., None, None]
    null = diff(np.where(s, A[None, :, ::-1], A[None]).mean(1))
    p = (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (n_perm + 1)
    return obs, float(lo), float(hi), float(p)


def summarise(cue, base=None):
    if base is not None:
        both = cue.index.intersection(base.index)
        if not len(both):
            print("WARNING: no (load, seed) in common with the baseline: no comparison\n")
            base = None
        else:
            if len(both) < len(cue):
                print(f"WARNING: {len(cue) - len(both)} trials have no baseline and are left out\n")
            cue, base = cue.loc[both], base.loc[both]
    loads = sorted(cue.index.get_level_values(0).unique())
    math = [l for l in loads if l != "trivial"]
    m = cue.index.get_level_values(0).isin(math)
    n_loads = cue[m].groupby(level=1).size()   # MATH: seeds with every math load only
    full = n_loads.index[n_loads == len(math)]
    pool = lambda t: t[t.index.get_level_values(0).isin(math) & t.index.get_level_values(1).isin(full)]
    sets = [(l, lambda t, l=l: t.xs(l, level=0)) for l in loads]
    if len(math) > 1:
        sets.append(("MATH", lambda t: pool(t).groupby(level=1).mean()))
    rows = []
    for name, pick in sets:
        c = pick(cue)
        if not len(c):
            continue
        r = dict(load=name, n_seeds=len(c), **c[COLS].mean(), rel=float(rel(c.direct.mean(), c.cot.mean())))
        if base is not None:
            b = pick(base).loc[c.index]
            d, lo, hi, p = compare(c[["direct", "cot"]].values, b[["direct", "cot"]].values)
            r.update({f"base_{k}": v for k, v in b[COLS].mean().items()},
                     base_rel=float(rel(b.direct.mean(), b.cot.mean())), d_rel=d, lo=lo, hi=hi, p=p)
        rows.append(r)
    return pd.DataFrame(rows)


def verdict(S):
    if "d_rel" not in S:
        return "NO BASELINE"
    r = S.iloc[-1]                             # MATH (or the only load)
    return "PROMISING" if r.hi < 0 else "WORSE" if r.lo > 0 else "NOT CLEAR"


def _p(p):
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def show(S):
    has = "d_rel" in S
    pair = lambda r, k, f: f"{r['base_' + k]:{f}} -> {r[k]:{f}}" if has else f"{r[k]:{f}}"
    T = pd.DataFrame([dict(load=r["load"], n=r["n_seeds"], direct=pair(r, "direct", ".3f"), cot=pair(r, "cot", ".3f"),
                           rel=pair(r, "rel", ".3f"), access=pair(r, "access", ".2f"), t1=pair(r, "t1", ".2f"),
                           len=pair(r, "len", ".0f"),
                           **(dict(d_rel=f"{r['d_rel']:+.3f}", ci=f"[{r['lo']:+.3f}, {r['hi']:+.3f}]",
                                   p=_p(r["p"])) if has else {})) for _, r in S.iterrows()])
    print(("baseline -> cue\n" if has else "") + T.to_string(index=False))


def write_log(path, S, tag, model, text, label):
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write("# Attentional-cue attempts (issue #21)\n\n"
                    "Written by summarize_cue_pilot.py. Relative blink = (direct - cot) / direct; change = cue minus "
                    "no-cue baseline on the same seeds, 95 % bootstrap CI and paired permutation p. "
                    "base = baseline value.\n\n"
                    "| date | tag | model | cue | words | load | n seeds | direct | cot | rel. blink (base) | change "
                    "| 95 % CI | p | access (base) | load accuracy (base) | verdict |\n" + "|---" * 16 + "|\n")
        for _, r in S.iterrows():
            has = "d_rel" in S
            b = lambda k, f: f" ({r['base_' + k]:{f}})" if has else ""
            stat = (f"{r['d_rel']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] | {_p(r['p'])}" if has else "– | – | –")
            f.write(f"| {datetime.date.today().isoformat()} | {tag} | {model} | \"{text}\" | {len(text.split())} "
                    f"| {r['load']} | {r['n_seeds']} | {r['direct']:.3f} | {r['cot']:.3f} | {r['rel']:.3f}{b('rel', '.3f')} "
                    f"| {stat} | {r['access']:.2f}{b('access', '.2f')} | {r['t1']:.2f}{b('t1', '.2f')} "
                    f"| {label if r['load'] == S.iloc[-1]['load'] else ''} |\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--baseline", default=None, help="no-cue CSV, same model (results/scale_<slug>.csv)")
    p.add_argument("--tag", default=None)
    p.add_argument("--skip-seeds", dest="skip_seeds", type=int, default=0,
                   help="leave out the first N seeds (those used by the pilot)")
    p.add_argument("--log", default=None, help="default: <csv folder>/cue_instruction_log.md")
    a = p.parse_args()
    read = lambda f: pd.read_csv(f, dtype=str, keep_default_na=False, usecols=lambda c: c != "raw_output")
    df, base = read(a.csv), None
    if a.baseline and os.path.exists(a.baseline):
        bdf = read(a.baseline)
        if set(bdf.model) != set(df.model):
            raise SystemExit(f"baseline is for {set(bdf.model)}, the pilot for {set(df.model)}")
        if any(c in bdf and bdf[c].isin(["True"] if c == "attention_cue" else set(bdf[c]) - {""}).any()
               for c in ("attention_cue", "cue_instruction")):
            raise SystemExit(f"{a.baseline} contains a cue: it is not a no-cue baseline")
        base = trial_table(bdf, a.skip_seeds)
    else:
        print(f"WARNING: baseline {a.baseline} not found: no comparison\n")
    if "cue_instruction" not in df:
        df["cue_instruction"] = ""
    tag = a.tag or os.path.basename(a.csv)[:-4]
    log = a.log or os.path.join(os.path.dirname(a.csv), "cue_instruction_log.md")
    for text, g in df.groupby("cue_instruction"):
        S = summarise(trial_table(g, a.skip_seeds), base)
        label = verdict(S)
        show(S)
        print(f'\ncue ({len(text.split())} words): "{text}"  -> {label}')
        if len(text.split()) > MAX_WORDS:
            print(f"NOTE: longer than {MAX_WORDS} words")
        if NAMES_TARGET.search(text):
            print("NOTE: the cue seems to name the target task")
        write_log(log, S, tag + (f" (seeds >= {a.skip_seeds})" if a.skip_seeds else ""), g.model.iloc[0], text, label)
    with open(a.csv[:-4] + "_excerpts.md", "w", encoding="utf-8") as f:
        f.write(f"# <Thinking> excerpts: {tag}\n\n{excerpts(a.csv)}")
    print(f"\nlogged to {log}\nexcerpts in {a.csv[:-4]}_excerpts.md")


if __name__ == "__main__":
    main()
