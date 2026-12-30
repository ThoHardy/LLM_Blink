"""Export (and thereby check) every number shown in docs/lab_night.html.

Recomputes from the CSVs in results/, with the repo's own summary functions:
  drift    lab re-run of 20 baseline seeds/load vs mpro's scale_gemma3_4b.csv (paired, per load x regime)
  order    order-instruction pilots (summarize_order_pilot.summarise): share of draws where the
           passphrase task is handled first, per sentence and load
  cue      attentional-cue pilots vs the no-cue baseline re-run on the lab (summarize_cue_pilot)
  step1    mpro reference rows from summary_conditions_gemma3_4b.csv (base, rank1, rank1_loadfirst)
  qwen3    Step 3 Campaign A rows (partial while it runs), plus the Qwen2.5 dense ladder from mpro
  jlens    J-lens pilot medians, when results/jlens_<slug>.csv exist
Writes docs/lab_night_data.js (window.NIGHT = {...}) and prints the key numbers.

Run from the folder that contains LLM_Blink/:  python LLM_Blink/docs/export_lab_night.py
"""
from __future__ import annotations
import glob, gzip, json, os, re, sys, datetime

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(REPO))
from LLM_Blink.analysis_rules import trial_rate                      # noqa: E402
from LLM_Blink import summarize_order_pilot as sop                  # noqa: E402
from LLM_Blink import summarize_cue_pilot as scp                    # noqa: E402
from LLM_Blink.readout import _thinking_region                      # noqa: E402

R = os.path.join(REPO, "results")
from zoneinfo import ZoneInfo
OUT = {"generated": datetime.datetime.now(ZoneInfo("Europe/Paris")).strftime("%d/%m %H:%M")}   # Paris time: what Ulysse reads
rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, usecols=lambda c: c != "raw_output")
f3 = lambda x: None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)

# ------------------------------------------------------------------ drift
def drift():
    def table(path):
        d = pd.read_csv(path, usecols=lambda c: c != "raw_output")
        d["report"] = trial_rate(d, "report_bits")
        d["access"] = trial_rate(d, "access_bits").where(d.regime == "cot")
        return d.set_index(["t1_load", "regime", "seed"])[["report", "access"]]
    new, old = table(f"{R}/cond_base_gemma3_4b_lab.csv"), table(f"{R}/scale_gemma3_4b.csv")
    both = new.join(old, how="inner", lsuffix="_lab", rsuffix="_mpro")
    rng, rows = np.random.default_rng(0), []
    for (load, regime), g in both.groupby(level=["t1_load", "regime"]):
        a, b = g.report_lab.to_numpy(float), g.report_mpro.to_numpy(float)
        dd = a - b
        boot = rng.choice(dd, (5000, len(dd))).mean(1)
        s = rng.choice([-1, 1], (10000, len(dd)))
        p = ((np.abs((s * dd).mean(1)) >= abs(dd.mean())).sum() + 1) / 10001
        rows.append(dict(load=load, regime=regime, n=len(g), mpro=f3(b.mean()), lab=f3(a.mean()), d=f3(dd.mean()),
                         lo=f3(np.quantile(boot, .025)), hi=f3(np.quantile(boot, .975)), p=f3(p)))
    return rows

# ------------------------------------------------------------------ order pilots
THOMAS = ["mathfirst", "mathbeforecopy", "copylast", "stepwise"]
OWN = ["twopass", "skipcopy", "reorder", "nomention"]
def order():
    out = []
    for tag in THOMAS + OWN:
        p = f"{R}/pilot_order_{tag}_gemma3_4b_lab.csv"
        if not os.path.exists(p):
            out.append(dict(tag=tag, who="thomas" if tag in THOMAS else "claude", status="pending"))
            continue
        df = rd(p)
        if "order_instruction" not in df or not len(df):
            out.append(dict(tag=tag, who="thomas" if tag in THOMAS else "claude", status="running"))
            continue
        S = sop.summarise(df)
        text = S.order_instruction.iloc[0] if len(S) else ""
        loads = [dict(load=r.t1_load, n_trials=int(r.n_trials), n_draws=int(r.n_draws), first=f3(r["first"]),
                      not_first=f3(r.not_first), absent=f3(r.absent), report=f3(r.report)) for _, r in S.iterrows()]
        done = len(loads) == 2 and all(l["n_trials"] == 10 for l in loads)
        ok = done and all(l["not_first"] >= sop.THRESHOLD for l in loads)
        # one short excerpt: start of the first draw's <Thinking>, first seed
        ex = None
        gz = p[:-4] + ".samples.jsonl.gz"
        if os.path.exists(gz):
            with gzip.open(gz, "rt") as f:
                for line in f:
                    d = json.loads(line)
                    if d.get("samples"):
                        ex = dict(load=d["t1_load"], seed=d["seed"], target=d["t2_task_name"],
                                  text=_thinking_region(d["samples"][0]).strip()[:420])
                        break
        out.append(dict(tag=tag, who="thomas" if tag in THOMAS else "claude", text=text,
                        status=("pass" if ok else "fail") if done else "running", loads=loads, excerpt=ex))
    return out

# ------------------------------------------------------------------ cue pilots
def cue():
    base = scp.trial_table(rd(f"{R}/pilot_cue_nocue_gemma3_4b_lab.csv"))
    out = {"baseline": [], "cues": []}
    S0 = scp.summarise(base)
    out["baseline"] = [dict(load=r.load, n=int(r.n_seeds), direct=f3(r.direct), cot=f3(r.cot), rel=f3(r.rel),
                            access=f3(r.access)) for _, r in S0.iterrows()]
    for tag in ["nomiss", "equal", "check"]:
        df = rd(f"{R}/pilot_cue_{tag}_gemma3_4b_lab.csv")
        S = scp.summarise(scp.trial_table(df), base)
        out["cues"].append(dict(tag=tag, text=df.cue_instruction.iloc[0], verdict=scp.verdict(S),
                                rows=[dict(load=r.load, n=int(r.n_seeds), direct=f3(r.direct), cot=f3(r.cot),
                                           rel=f3(r.rel), base_rel=f3(r.base_rel), d=f3(r.d_rel), lo=f3(r.lo),
                                           hi=f3(r.hi), p=f3(r.p), access=f3(r.access), base_access=f3(r.base_access))
                                      for _, r in S.iterrows()]))
    return out

# ------------------------------------------------------------------ Step 1 reference (mpro)
def step1():
    s = pd.read_csv(f"{R}/summary_conditions_gemma3_4b.csv")
    s = s[(s.load == "ALL") & s.condition.isin(["campaignA_base", "rank1", "rank1_loadfirst", "loadfirst", "cue"])]
    return [dict(condition=r.condition, direct=f3(r.direct), cot=f3(r.cot), rel=f3(r.rel_blink),
                 access=f3(r.access_cot), tau=f3(r.order_tau_cot)) for _, r in s.iterrows()]

# ------------------------------------------------------------------ Campaign A rows (Qwen3 on the lab, Qwen2.5 on mpro)
def campaign(slug):
    p = f"{R}/scale_{slug}.csv"
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p, usecols=lambda c: c != "raw_output")
    if not len(d):
        return None
    d["rep"] = trial_rate(d, "report_bits")
    d["acc"] = trial_rate(d, "access_bits")
    rows = []
    for load, g in list(d.groupby("t1_load")) + [("ALL", d)]:
        m = g.groupby("regime").rep.mean()
        dr, co = m.get("direct", np.nan), m.get("cot", np.nan)
        c = g[g.regime == "cot"]
        rows.append(dict(load=load, n_cot=int(len(c)), n_direct=int((g.regime == "direct").sum()),
                         direct=f3(dr), cot=f3(co), rel=f3((dr - co) / dr if dr > 0 else np.nan),
                         access=f3(c.acc.mean()), t1=f3(c.t1_mean.mean()),
                         trunc=f3(g.frac_truncated.astype(float).max())))
    return rows

def qwen():
    lab = {s: campaign(s) for s in ["qwen3_4b", "qwen3_30b-a3b", "qwen3_32b"]}
    mpro = {s: campaign(s) for s in ["qwen2.5_0.5b", "qwen2.5_1.5b", "qwen2.5_3b", "qwen2.5_7b", "qwen2.5_14b", "qwen2.5_32b"]}
    return dict(lab=lab, mpro=mpro)

# ------------------------------------------------------------------ J-lens
def jlens():
    """The three questions of issue #25, per model, from results/jlens_<slug>.csv."""
    out = {}
    rng = np.random.default_rng(0)
    def perm_p(dd, n=20000):
        dd = np.asarray(dd, float); s = rng.choice([-1, 1], (n, len(dd)))
        return float(((np.abs((s * dd).mean(1)) >= abs(dd.mean())).sum() + 1) / (n + 1))
    for p in sorted(glob.glob(f"{R}/jlens_*.csv")):
        if p.endswith("_qc.csv") or "smoke" in p:
            continue
        slug = re.match(r".*/jlens_(.+)\.csv", p).group(1)
        d = pd.read_csv(p); q = pd.read_csv(p.replace(".csv", "_qc.csv"))
        L = sorted(d.layer.unique()); mid = (L[len(L) * 4 // 10], L[len(L) * 6 // 10])   # middle fifth of the layers
        stim = lambda x, col: x.groupby(["t1_load", "seed", "draw"])[col].median().groupby(level=[0, 1]).median()
        # Q1: "Lastly / finally / final" at middle layers, per position (line starts vs block start vs mid-line)
        lastly = {}
        for lens in ("jlens", "logit"):
            x = d[(d.lens == lens) & d.layer.between(*mid)]
            rows = {}
            for name, sel in [("cot_start", x.position == "cot_start"), ("cot_line", x.position == "cot_line"),
                              ("cot_count", x.position == "cot_count"),
                              ("cot_end_nocount", (x.position == "cot_end") & ~x.after_count),
                              ("cot_end_aftercount", (x.position == "cot_end") & x.after_count),
                              ("cot_name", x.position == "cot_name")]:
                v = stim(x[sel], "rank_last")
                if len(v):
                    rows[name] = dict(n=int(len(v)), med=f3(v.median()), q1=f3(v.quantile(.25)), q3=f3(v.quantile(.75)))
            c = x[x.position == "cot_count"]
            a, b = stim(c[~c.in_cot], "rank_last"), stim(c[c.in_cot], "rank_last")
            both = a.index.intersection(b.index)
            dd = np.log10(a.loc[both]) - np.log10(b.loc[both])
            rows["count_split"] = dict(n_absent=int(len(a)), med_absent=f3(a.median()), n_present=int(len(b)),
                                       med_present=f3(b.median()), n_paired=int(len(both)),
                                       d_log10=f3(dd.mean()) if len(dd) else None, p=f3(perm_p(dd)) if len(dd) > 2 else None)
            lastly[lens] = rows
        # Q2: end of the CoT, target never mentioned: rank of the target's name, later reported vs omitted (paired within stimulus)
        e = d[d.position == "cot_end"]; q2 = {}
        for lens in ("jlens", "logit"):
            w = e[e.lens == lens].groupby(["t1_load", "seed", "in_fa", "layer"]).rank_target.median().reset_index()
            w["lr"] = np.log10(w.rank_target)
            pv = w.pivot_table(index=["t1_load", "seed", "layer"], columns="in_fa", values="lr").dropna()
            if True in pv and False in pv:
                dd = (pv[True] - pv[False]).groupby(level=[0, 1]).mean()
                ab = e[e.lens == lens].groupby(["t1_load", "seed"]).rank_absent.median()
                q2[lens] = dict(n_paired=int(len(dd)), d_log10=f3(dd.mean()), sd=f3(dd.std()), p=f3(perm_p(dd)))
        # Q3: positive control (right after "Task"): first layer where the median target rank is <= 10, and 1
        q3 = {}
        for pos in ("cot_name", "fa_name"):
            for lens in ("jlens", "logit"):
                m = d[(d.position == pos) & (d.lens == lens)].groupby(["layer", "t1_load", "seed"]).rank_target.median().groupby("layer").median()
                q3[f"{pos}|{lens}"] = dict(top10=int(m[m <= 10].index.min()) if (m <= 10).any() else None,
                                           top1=int(m[m <= 1].index.min()) if (m <= 1).any() else None)
        out[slug] = dict(n_stimuli=int(d[["t1_load", "seed"]].drop_duplicates().shape[0]), n_draws=int(q.shape[0]),
                         nll=f3(q.nll.mean()), entropy=f3(q.entropy.mean()), n_layers=len(L), mid=[int(mid[0]), int(mid[1])],
                         lastly=lastly, q2=q2, q3=q3)
    return out

def explore():
    """Passphrase quoted (access) / returned (report) in CoT: rank 3 (lab exploration) vs last (Campaign A, mpro)."""
    out = {}
    for f, tag in [(f"{R}/explore_rank3_qwen2.5_7b_lab.csv", "rank3"), (f"{R}/scale_qwen2.5_7b.csv", "last")]:
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f, usecols=lambda c: c != "raw_output")
        d = d[(d.regime == "cot") & d.t1_load.isin(["math_bench_2", "math_bench_4", "math_bench_5"])]
        out[f"{tag}_access"] = f3(trial_rate(d, "access_bits").mean()); out[f"{tag}_report"] = f3(trial_rate(d, "report_bits").mean())
        out[f"{tag}_n"] = int(len(d))
    return out

OUT.update(explore=explore(), drift=drift(), order=order(), cue=cue(), step1=step1(), qwen=qwen(), jlens=jlens())
with open(os.path.join(HERE, "lab_night_data.js"), "w") as f:
    f.write("window.NIGHT = " + json.dumps(OUT, ensure_ascii=False) + ";\n")

# ------------------------------------------------------------------ printed check
print("drift (report, lab - mpro):", [(r["load"], r["regime"], r["d"], r["p"]) for r in OUT["drift"]])
for o in OUT["order"]:
    print("order", o["tag"], o["status"], [(l["load"], l["not_first"], l["report"]) for l in o.get("loads", [])])
for c in OUT["cue"]["cues"]:
    r = c["rows"][-1]
    print("cue", c["tag"], c["verdict"], r["load"], r["base_rel"], "->", r["rel"], "d", r["d"], [r["lo"], r["hi"]], "p", r["p"])
for s, rows in OUT["qwen"]["lab"].items():
    print("qwen3", s, None if rows is None else [(r["load"], r["n_cot"], r["rel"]) for r in rows])
for s, j in OUT["jlens"].items():
    print("jlens", s, j["n_stimuli"], j["n_draws"], "nll", j["nll"], "entropy", j["entropy"], "mid", j["mid"])
    print("  Q1", json.dumps(j["lastly"]["jlens"]))
    print("  Q2", j["q2"]); print("  Q3", j["q3"])
