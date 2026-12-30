"""Drift check for runs on the lab machine (issue #21, 2026-12-29): does the lab setup
(user-space Ollama 0.40.12 on CUDA, gemma3:4b manifest 68ceab7e) reproduce mpro's
results/scale_gemma3_4b.csv (Ollama 0.40.12 on Metal, digest a2af6cc3) on the same seeds?

Usage (from the folder that contains LLM_Blink/):
    python LLM_Blink/lab_drift_check.py [lab_csv] [mpro_csv]
Per load x regime, on the seeds present in both files: report, access, t1 (old = mpro,
new = lab), the lab - mpro difference with a 95 % bootstrap CI over seeds, and a paired
permutation p (swap the two machines within seed). Report = flags P/E/N on untruncated draws
(analysis_rules.trial_rate), as in the pilot summaries.
"""
from __future__ import annotations
import os, sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
from LLM_Blink.analysis_rules import trial_rate  # noqa: E402

R = os.path.join(_HERE, "results")
lab = sys.argv[1] if len(sys.argv) > 1 else f"{R}/cond_base_gemma3_4b_lab.csv"
ref = sys.argv[2] if len(sys.argv) > 2 else f"{R}/scale_gemma3_4b.csv"


def table(path):
    d = pd.read_csv(path)
    d["report"] = trial_rate(d, "report_bits")
    d["access"] = trial_rate(d, "access_bits").where(d.regime == "cot")
    d["t1"] = d["t1_mean"]
    return d.set_index(["t1_load", "regime", "seed"])[["report", "access", "t1"]]


def boot(x, rng, n=5000):
    m = rng.choice(x, (n, len(x))).mean(1)
    return np.quantile(m, [.025, .975])


def perm_p(a, b, rng, n=10000):
    d = a - b
    obs = abs(d.mean())
    s = rng.choice([-1, 1], (n, len(d)))
    return float(((np.abs((s * d).mean(1)) >= obs).sum() + 1) / (n + 1))


new, old = table(lab), table(ref)
both = new.join(old, lsuffix="_lab", rsuffix="_mpro", how="inner")
rng = np.random.default_rng(0)
rows = []
for (load, regime), g in both.groupby(level=["t1_load", "regime"]):
    row = dict(load=load, regime=regime, n=len(g))
    for m in ("report", "access", "t1"):
        a, b = g[f"{m}_lab"].to_numpy(float), g[f"{m}_mpro"].to_numpy(float)
        if np.isnan(a).all():
            continue
        lo, hi = boot(a - b, rng)
        row.update({f"{m}_mpro": b.mean(), f"{m}_lab": a.mean(), f"d_{m}": (a - b).mean(),
                    f"d_{m}_ci": f"[{lo:+.3f},{hi:+.3f}]", f"p_{m}": perm_p(a, b, rng)})
    rows.append(row)
out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(out.round(3).to_string(index=False))
print(f"\n{len(both)} (load, regime, seed) trials in common; lab file {os.path.basename(lab)}, "
      f"mpro file {os.path.basename(ref)}")
