"""J-lens pilot (issue #25) on transcripts where the passphrase is NOT the last task (autonomous exploration,
Claude, 2026-12-30). Thin wrapper around jlens_pilot.py, which is left untouched: it only changes
  - the transcript file read (--samples, instead of results/scale_<slug>.samples.jsonl.gz), and
  - the passphrase rank used to rebuild each prompt (--passphrase-rank, instead of passphrase_last=True).
Why: on qwen2.5_7b with the passphrase last, "Lastly" before "I found N tasks" was ~20x stronger when the
passphrase had been skipped; but skipping the last task also means "end of the stream not reached". With the
passphrase in the middle (rank 3 of 5), a skipped passphrase leaves the end of the stream reached.

Usage (from the folder that contains LLM_Blink/):
    python LLM_Blink/lab_jlens_rank.py --samples LLM_Blink/results/explore_rank3_qwen2.5_7b_lab.samples.jsonl.gz \
        --passphrase-rank 3 --hf-model ... --slug explore_rank3_qwen2.5_7b --lens ... --n-stimuli 72 --per-cell 3
"""
import os, sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
from LLM_Blink import jlens_pilot as jp                                          # noqa: E402
from LLM_Blink.stimuli import TrialConfig, build_trial                          # noqa: E402

argv, samples, rank = list(sys.argv), None, None
for flag in ("--samples", "--passphrase-rank"):
    i = argv.index(flag)
    val = argv[i + 1]
    del argv[i:i + 2]
    if flag == "--samples":
        samples = os.path.abspath(val)
    else:
        rank = int(val)
sys.argv = argv


def trial_of(d):
    tr = build_trial(TrialConfig(n_tasks=5, naming="non-ordered", t1_load=d["t1_load"], regime="cot",
                                 seed=int(d["seed"]), passphrase_rank=rank))
    assert (tr.t2_phrase, tr.t2_task_name) == (d["t2_phrase"], d["t2_task_name"]), "prompt does not match the log"
    return tr


_pick = jp.pick
jp.pick = lambda path, *a, **k: _pick(samples, *a, **k)     # read our transcripts instead of scale_<slug>
jp.trial_of = trial_of
jp.main()
