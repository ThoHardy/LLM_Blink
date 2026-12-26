"""Summarise an order-instruction pilot (issue #21) and log the attempt.

Usage (from the folder that contains LLM_Blink/):
    python LLM_Blink/summarize_order_pilot.py LLM_Blink/results/pilot_order_<tag>_<slug>.csv [--tag TAG]

Per load (cot draws only; truncated draws and draws without a <Thinking> block
are excluded, as in analysis_rules):
    first      share of draws where the passphrase task is processed FIRST (proc_rank == 1)
    not_first  1 - first  (processed later OR never processed)  <- decision metric
    later      processed, but not first (proc_rank > 1)
    last       processed after every other processed task (order_tau == +1 under load_first)
    absent     never processed in <Thinking> (empty proc_rank)
    tau        mean order_tau over draws where it is defined
    report     share of draws reporting the passphrase (flags P/E/N)
Decision rule (issue #21): PASS if not_first >= 0.80 in every load.

Appends one line per (instruction, load) to results/order_instruction_log.md
and writes 3 <Thinking> excerpts to <csv stem>_excerpts.md.
"""
from __future__ import annotations
import argparse, datetime, gzip, json, os, sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
from LLM_Blink.readout import _thinking_region  # noqa: E402

THRESHOLD = 0.80


def _per(cell):
    if not isinstance(cell, str) or cell == "":
        return []
    return [x for x in cell.split(";")]


def _draws(row):
    ranks, taus = _per(row.proc_rank_per), _per(row.order_tau_per)
    trunc, think = _per(row.trunc_per), _per(row.has_thinking_per)
    rep = _per(row.report_bits)
    out = []
    for i in range(len(ranks)):
        if trunc and trunc[i] == "1":
            continue
        if think and think[i] != "1":
            continue
        out.append(dict(rank=int(float(ranks[i])) if ranks[i] else None,
                        tau=float(taus[i]) if i < len(taus) and taus[i] else np.nan,
                        report=float(rep[i]) if i < len(rep) and rep[i] else np.nan))
    return out


def summarise(df):
    rows = []
    keys = ["order_instruction", "compute_order", "passphrase_spec", "t1_load"]
    for k, g in df[df.regime == "cot"].groupby(keys, dropna=False):
        d = pd.DataFrame([x for _, r in g.iterrows() for x in _draws(r)])
        n = len(d)
        if n == 0:
            continue
        rk = d["rank"]
        rows.append(dict(zip(keys, k), model=g.model.iloc[0], n_trials=len(g), n_draws=n,
                         n_excluded=int(sum(len(_per(r.proc_rank_per)) for _, r in g.iterrows()) - n),
                         first=float((rk == 1).mean()), not_first=float((rk != 1).mean()),
                         later=float(((rk.notna()) & (rk > 1)).mean()),
                         last=float((d.tau == 1).mean()), absent=float(rk.isna().mean()),
                         tau=float(d.tau.mean()), report=float(d.report.mean())))
    return pd.DataFrame(rows)


def excerpts(csv_path, n=3, chars=700):
    stem = csv_path[:-4]
    path = next((p for p in (stem + ".samples.jsonl", stem + ".samples.jsonl.gz") if os.path.exists(p)), None)
    if path is None:
        return "(no samples.jsonl[.gz] next to the CSV: run with --keep-logs)\n"
    op = gzip.open if path.endswith(".gz") else open
    out, seen = [], set()
    with op(path, "rt") as f:
        for line in f:
            d = json.loads(line)
            if d.get("regime") != "cot" or d["seed"] in seen or not d.get("samples"):
                continue
            seen.add(d["seed"])
            think = _thinking_region(d["samples"][0]).strip()
            out.append(f"**{d['t1_load']}, seed {d['seed']}** (passphrase task: {d['t2_task_name']})\n\n"
                       f"```\n{think[:chars]}{' [...]' if len(think) > chars else ''}\n```\n")
            if len(out) == n:
                break
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--tag", default=None)
    p.add_argument("--log", default=None, help="default: <csv folder>/order_instruction_log.md")
    a = p.parse_args()
    df = pd.read_csv(a.csv, dtype=str, keep_default_na=False)
    if "order_instruction" not in df:
        df["order_instruction"] = ""
    S = summarise(df)
    tag = a.tag or os.path.basename(a.csv)[:-4]
    pd.set_option("display.width", 200)
    print(S[["t1_load", "n_trials", "n_draws", "n_excluded", "first", "not_first", "later", "last",
             "absent", "tau", "report"]].round(3).to_string(index=False))
    for instr, g in S.groupby("order_instruction"):
        ok = bool((g.not_first >= THRESHOLD).all())
        print(f'\ninstruction: "{instr}"  compute_order={g.compute_order.iloc[0]}  '
              f'-> {"PASS" if ok else "FAIL"} (not_first >= {THRESHOLD:.0%} in every load)')

    log = a.log or os.path.join(os.path.dirname(a.csv), "order_instruction_log.md")
    new = not os.path.exists(log)
    with open(log, "a", encoding="utf-8") as f:
        if new:
            f.write("# Order-instruction attempts (issue #21)\n\n"
                    "Written by summarize_order_pilot.py. Draws: cot, not truncated, with a "
                    "<Thinking> block. not_first = share of draws where the passphrase task is not "
                    "processed first (decision: >= 0.80 in every load).\n\n"
                    "| date | tag | model | instruction | compute_order | rank | load | n trials | n draws "
                    "| not_first | later | last | absent | tau | report |\n"
                    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        today = datetime.date.today().isoformat()
        for r in S.itertuples():
            f.write(f"| {today} | {tag} | {r.model} | \"{r.order_instruction}\" | {r.compute_order} "
                    f"| {r.passphrase_spec} | {r.t1_load} | {r.n_trials} | {r.n_draws} | {r.not_first:.2f} "
                    f"| {r.later:.2f} | {r.last:.2f} | {r.absent:.2f} | {r.tau:+.2f} | {r.report:.2f} |\n")
    ex = excerpts(a.csv)
    with open(a.csv[:-4] + "_excerpts.md", "w", encoding="utf-8") as f:
        f.write(f"# <Thinking> excerpts: {tag}\n\n{ex}")
    print(f"\nlogged to {log}\nexcerpts in {a.csv[:-4]}_excerpts.md\n")
    print(ex)


if __name__ == "__main__":
    main()
