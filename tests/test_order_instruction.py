"""Free-text order instruction (2026-12-08, issue #21 pilot).

Offline. Checks that the default prompt is unchanged, that the free text
replaces the fixed compute-order sentence at the same place without touching
the stream or the worked example, that probe_pilot logs and resumes on it, and
runs probe_pilot + summarize_order_pilot end to end with a fake model.
Run: ``python3 -B -m pytest tests/test_order_instruction.py``.
"""
from __future__ import annotations
import os, sys, csv, json
from types import SimpleNamespace

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(_REPO))
from LLM_Blink.stimuli import TrialConfig, build_trial, _COMPUTE_ORDER_SENTENCE  # noqa: E402

TEXT = "Think about the math tasks first."


def _cfg(**kw):
    base = dict(n_tasks=5, naming="non-ordered", t1_load="math_bench_4",
                regime="cot", seed=11, passphrase_rank=1)
    base.update(kw)
    return TrialConfig(**base)


@pytest.mark.parametrize("order", ["none", "load_first", "reverse"])
def test_empty_instruction_is_byte_exact(order):
    a = build_trial(_cfg(compute_order=order))
    for empty in (None, "", "   "):
        assert build_trial(_cfg(compute_order=order, order_instruction=empty)).user == a.user


@pytest.mark.parametrize("order", ["none", "load_first"])
@pytest.mark.parametrize("cue", [False, True])
def test_instruction_replaces_fixed_sentence_in_place(order, cue):
    a = build_trial(_cfg(compute_order=order, attention_cue=cue))
    b = build_trial(_cfg(compute_order=order, attention_cue=cue,
                         order_instruction="  " + TEXT + " "))
    fixed = _COMPUTE_ORDER_SENTENCE[order]
    rules_a, rest_a = a.user.split("\nEXAMPLE", 1)
    rules_b, rest_b = b.user.split("\nEXAMPLE", 1)
    assert rest_a == rest_b                      # example, stream, format untouched
    assert a.tasks == b.tasks and a.t2_phrase == b.t2_phrase
    cue_s = " Make sure to answer ALL the tasks." if cue else ""
    assert rules_b.endswith(" " + TEXT + cue_s)
    head = rules_a[: len(rules_a) - len(fixed + cue_s)]
    assert rules_b == head + " " + TEXT + cue_s
    assert fixed == "" or fixed not in rules_b


def test_multiline_instruction_raises():
    with pytest.raises(ValueError):
        build_trial(_cfg(order_instruction="Think first.\nThen copy."))


def test_resume_key_and_old_csvs():
    from LLM_Blink.probe_pilot import _cell_key
    row = dict(n_tasks="5", naming="non-ordered", t1_load="trivial", regime="cot",
               passphrase_last="True", seed="7", base_temp="1.0")
    assert _cell_key(row) == _cell_key(dict(row, order_instruction=""))
    assert _cell_key(row) != _cell_key(dict(row, order_instruction=TEXT))
    assert _cell_key(dict(row, order_instruction=TEXT)) != _cell_key(
        dict(row, order_instruction="Do the math first."))


def test_rescore_rebuilds_the_custom_prompt():
    from LLM_Blink.rescore_flags import _trial
    row = dict(n_tasks="5", naming="non-ordered", t1_load="math_bench_4", regime="cot",
               passphrase_spec="1", compute_order="load_first", seed="11",
               order_instruction=TEXT)
    assert _trial(row).user == build_trial(_cfg(compute_order="load_first",
                                                order_instruction=TEXT)).user
    old = {k: v for k, v in row.items() if k != "order_instruction"}
    assert _trial(old).user == build_trial(_cfg(compute_order="load_first")).user


def _fake_text(tr, first):
    """Synthetic trajectory: passphrase task processed first or last in <Thinking>."""
    pp = tr.t2_task_name
    loads = [t["name"] for t in tr.tasks if t["kind"] != "passphrase"]
    order = [pp] + loads if first else loads + [pp]
    think = " ".join(f"Task {n}: done." for n in order)
    ans = "\n".join(f"- Task {t['name']}: {t['answer']}" for t in tr.tasks)
    return f"<Thinking>\n{think}\n</Thinking>\n<Final_Answers>\n{ans}\n</Final_Answers>"


def test_pilot_end_to_end(tmp_path, monkeypatch):
    import LLM_Blink.probe_pilot as P
    import LLM_Blink.summarize_order_pilot as S
    calls = {"n": 0}

    def fake_traj(model, tok, tr, **kw):
        assert " " + TEXT in tr.user
        return SimpleNamespace(text=_fake_text(tr, first=False), output_truncated=False)

    def fake_resample(model, tok, tr, k=5, **kw):
        calls["n"] += 1
        texts = [_fake_text(tr, first=(i == 0)) for i in range(k)]   # 1 in k processed first
        return texts, [False] * k

    monkeypatch.setattr(P, "_load", lambda a: (object(), None))
    monkeypatch.setattr(P, "generate_trajectory", fake_traj)
    monkeypatch.setattr(P, "resample_full", fake_resample)
    out = str(tmp_path / "pilot_order_mathfirst_fake.csv")
    monkeypatch.setattr(sys, "argv", [
        "probe_pilot.py", "--model", "fake", "--loads", "math_bench_2", "math_bench_5",
        "--regimes", "cot", "--n-tasks", "5", "--n-seeds", "3", "--resample-full", "5",
        "--report-forks", "0", "--access", "on", "--budget", "none", "--keep-logs",
        "--passphrase-rank", "1", "--compute-order", "load_first",
        "--order-instruction", "  Think about   the math tasks first. ", "--out", out])
    P.main()
    assert calls["n"] == 6
    rows = list(csv.DictReader(open(out)))
    assert {r["order_instruction"] for r in rows} == {TEXT}
    assert rows[0]["proc_rank_per"].split(";") == ["1", "5", "5", "5", "5"]
    P.main()                                       # resume: nothing re-run
    assert calls["n"] == 6

    monkeypatch.setattr(sys, "argv", ["summarize_order_pilot.py", out, "--tag", "mathfirst"])
    S.main()
    log = open(tmp_path / "order_instruction_log.md").read()
    assert f'"{TEXT}"' in log and log.count("| mathfirst |") == 2
    assert "| 0.80 |" in log                       # not_first = 4/5 in both loads
    ex = open(out[:-4] + "_excerpts.md").read()
    assert ex.count("```") == 6
