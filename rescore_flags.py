"""Re-score saved resample-full CSVs from their transcripts with the current read-out.

For each ``results/<name>.csv`` with a ``<name>.samples.jsonl.gz`` beside it, every
trial is rebuilt from its logged condition and seed, its K saved draws are scored
again with ``resample.score_full_samples`` (report flags P/E/N/0, load accuracy =
flag P, access only inside a <Thinking> block), and the CSV is rewritten in place:
the score columns are replaced, and ``report_flag_per``, ``has_thinking_per`` and
``trunc_per`` are added before ``raw_output``. Every other column is kept as text.

    from LLM_Blink.rescore_flags import rescore_csv
    rescore_csv("LLM_Blink/results/scale_gemma3_4b.csv")
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import sys
from types import SimpleNamespace

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

from LLM_Blink.stimuli import build_trial                                   # noqa: E402
from LLM_Blink.resample import score_full_samples                           # noqa: E402
from LLM_Blink.readout import t2_in_cot, access_cues, target_flag, target_reported  # noqa: E402
from LLM_Blink import probe_pilot as pp                                      # noqa: E402

NEW_COLS = ["report_flag_per", "has_thinking_per", "trunc_per"]
csv.field_size_limit(2**31 - 1)


def _trial(row):
    g = lambda k: row.get(k) if row.get(k) not in (None, "") else pp.COND_DEFAULTS.get(k, "")
    spec = row.get("passphrase_spec") or ("last" if row.get("passphrase_last") in ("True", "") else "random")
    _, pl, pr = pp._passphrase_spec(spec)
    order = g("compute_order")
    if not row.get("compute_order") and row.get("report_order") not in (None, "", "none"):
        raise ValueError(f"report_order={row['report_order']!r} has no compute_order equivalent here")
    a = SimpleNamespace(n_tasks=int(row["n_tasks"]), naming=row["naming"], pp_last=pl, pp_rank=pr,
                        anti_enumeration=str(g("anti_enumeration")) == "True",
                        compute_order=order, example_order=g("example_order"),
                        target_kind=g("target_kind"), attention_cue=str(g("attention_cue")) == "True",
                        load_engagement=g("load_engagement"),
                        order_instruction=g("order_instruction"),
                        cue_instruction=g("cue_instruction"))
    return build_trial(pp._trial_config(a, row["t1_load"], row["regime"], int(row["seed"])))


def rescore_csv(path):
    gz = path[:-4] + ".samples.jsonl.gz"
    with gzip.open(gz, "rt") as f:
        logs = {(r["t1_load"], r["regime"], int(r["seed"])): r for r in map(json.loads, f) if r}
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        header, rows = list(rd.fieldnames), list(rd)
    for c in NEW_COLS:
        if c not in header:
            header.insert(header.index("raw_output") if "raw_output" in header else len(header), c)
    n = 0
    for row in rows:
        log = logs[(row["t1_load"], row["regime"], int(row["seed"]))]
        tr = _trial(row)
        if tr.t2_phrase != row["t2_phrase"] or tr.t2_task_name != row["t2_task_name"]:
            raise ValueError(f"{path}: trial rebuild mismatch at seed {row['seed']}")
        sc = score_full_samples(log["samples"], tr, score_access=(row["regime"] == "cot"))
        row.update(
            s_report=sc["s_report"],
            s_access="" if sc["s_access"] is None else sc["s_access"],
            report_bits=pp._join(sc["report_bits"]),
            access_bits="" if sc["access_bits"] is None else pp._join(sc["access_bits"]),
            t1_per=pp._join(sc["t1_per"]), t1_mean=pp._mean(sc["t1_per"]),
            report_flag_per=pp._join(sc["report_flag_per"]),
            has_thinking_per=pp._join(sc["has_thinking_per"]),
            trunc_per=pp._join(int(bool(t)) for t in log["truncs"]),
            realized_report_contains=int(target_reported(target_flag(log["base"], tr))),
            realized_t2_in_cot=(int(t2_in_cot(log["base"], access_cues(tr), tr.t2_task_name,
                                               require_thinking=True))
                                if row["regime"] == "cot" else ""),
        )
        if "proc_rank_per" in header:
            row.update(proc_rank_per=pp._join(sc["proc_rank_per"]),
                       order_tau_per=pp._join(sc["order_tau_per"]),
                       order_tau_mean=pp._mean(sc["order_tau_per"]))
        n += 1
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader(); w.writerows(rows)
    return n


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, rescore_csv(p), "rows")
