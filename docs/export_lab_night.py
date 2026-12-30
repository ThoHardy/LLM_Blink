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
    out = {}
    for p in glob.glob(f"{R}/jlens_*.csv"):
        if p.endswith("_qc.csv") or "smoke" in p:
            continue
        slug = re.match(r".*/jlens_(.+)\.csv", p).group(1)
        d = pd.read_csv(p)
        q = pd.read_csv(p.replace(".csv", "_qc.csv"))
        # per stimulus median over draws, then median and quartiles over stimuli
        g = d.groupby(["lens", "position", "layer", "t1_load", "seed"]).agg(
            rt=("rank_target", "median"), ra=("rank_absent", "median"), rl=("rank_last", "median"),
            rs=("rank_stop", "median")).reset_index()
        curves = {}
        for (lens, pos), h in g.groupby(["lens", "position"]):
            curves[f"{lens}|{pos}"] = {k: [[int(l), *[f3(np.log10(x)) for x in v.quantile([.25, .5, .75])]]
                                           for l, v in h.groupby("layer")[k]] for k in ("rt", "ra", "rl", "rs")}
        n_stim = int(d[["t1_load", "seed"]].drop_duplicates().shape[0])
        # outcome split at the end of the CoT (target absent from the CoT): reported vs omitted in the answer
        e = d[(d.position == "cot_end")]
        split = {}
        for (lens, fa), h in e.groupby(["lens", "in_fa"]):
            m = h.groupby(["layer", "t1_load", "seed"]).rank_target.median().reset_index()
            split[f"{lens}|{'reported' if fa else 'omitted'}"] = [[int(l), f3(np.log10(v.median())), int(len(v))]
                                                                   for l, v in m.groupby("layer").rank_target]
        out[slug] = dict(n_stimuli=n_stim, n_draws=int(q.shape[0]), nll=f3(q.nll.mean()), entropy=f3(q.entropy.mean()),
                         layers=sorted(int(x) for x in d.layer.unique()), curves=curves, split=split)
    return out

OUT.update(drift=drift(), order=order(), cue=cue(), step1=step1(), qwen=qwen(), jlens=jlens())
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
    print("jlens", s, j["n_stimuli"], j["n_draws"], "nll", j["nll"], "entropy", j["entropy"])
