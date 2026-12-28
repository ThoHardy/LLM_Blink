"""Free-text attentional cue (2026-12-26, issue #21 pilot).

Offline. Default prompt unchanged, the free text sits where the fixed cue does,
probe_pilot logs / resumes / rescores on it, and probe_pilot +
summarize_cue_pilot run end to end with a fake model.
Run: ``python3 -B -m pytest tests/test_attention_cue_text.py``.
"""
from __future__ import annotations
import csv, os, sys
from types import SimpleNamespace

import numpy as np
import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(_REPO))
from LLM_Blink.stimuli import TrialConfig, build_trial, _ATTENTION_CUE  # noqa: E402

TEXT = "Do not leave out any task."


def _cfg(**kw):
    base = dict(n_tasks=5, naming="non-ordered", t1_load="math_bench_4", regime="cot", seed=11)
    base.update(kw)
    return TrialConfig(**base)


@pytest.mark.parametrize("cue", [False, True])
@pytest.mark.parametrize("regime", ["cot", "direct"])
def test_empty_cue_is_byte_exact(cue, regime):
    a = build_trial(_cfg(attention_cue=cue, regime=regime))
    for empty in (None, "", "   "):
        assert build_trial(_cfg(attention_cue=cue, regime=regime, cue_instruction=empty)).user == a.user


@pytest.mark.parametrize("cue", [False, True])
@pytest.mark.parametrize("order_text", [None, "Start with the last task."])
def test_text_takes_the_place_of_the_fixed_cue(cue, order_text):
    fixed = build_trial(_cfg(attention_cue=True, order_instruction=order_text))
    text = build_trial(_cfg(attention_cue=cue, order_instruction=order_text, cue_instruction=f"  {TEXT} "))
    assert fixed.user.count(_ATTENTION_CUE) == 1
    assert text.user == fixed.user.replace(_ATTENTION_CUE, " " + TEXT)
    assert text.tasks == fixed.tasks


def test_fixed_cue_sentence_as_text_gives_the_same_prompt():
    assert (build_trial(_cfg(cue_instruction=_ATTENTION_CUE)).user
            == build_trial(_cfg(attention_cue=True)).user)


def test_multiline_cue_raises():
    with pytest.raises(ValueError):
        build_trial(_cfg(cue_instruction="Look twice.\nAnswer."))


def test_resume_key_and_rescore():
    from LLM_Blink.probe_pilot import _cell_key
    from LLM_Blink.rescore_flags import _trial
    row = dict(n_tasks="5", naming="non-ordered", t1_load="math_bench_4", regime="cot",
               passphrase_spec="last", seed="11", base_temp="1.0")
    assert _cell_key(row) == _cell_key(dict(row, cue_instruction=""))
    assert len({_cell_key(row), _cell_key(dict(row, cue_instruction=TEXT)),
                _cell_key(dict(row, cue_instruction="Look twice."))}) == 3
    assert _trial(row).user == build_trial(_cfg()).user
    assert _trial(dict(row, cue_instruction=TEXT)).user == build_trial(_cfg(cue_instruction=TEXT)).user


def test_compare_sign_and_null():
    from LLM_Blink.summarize_cue_pilot import compare
    rng = np.random.default_rng(0)
    b = np.column_stack([np.ones(30), rng.uniform(.5, .9, 30)])
    d, lo, hi, p = compare(np.column_stack([np.ones(30), np.minimum(b[:, 1] + .1, 1)]), b)
    assert d == pytest.approx(-.1, abs=1e-9) and hi < 0 and p < .001
    assert compare(b, b)[0] == 0 and compare(b, b)[3] == 1


def _fake_text(tr, report):
    pp = tr.t2_task_name
    think = " ".join(f"Task {t['name']}: done." for t in tr.tasks)
    ans = "\n".join(f"- Task {t['name']}: {t['answer']}" for t in tr.tasks if report or t["name"] != pp)
    head = f"<Thinking>\n{think}\n</Thinking>\n" if tr.config.regime == "cot" else ""
    return f"{head}<Final_Answers>\n{ans}\n</Final_Answers>"


def test_pilot_end_to_end(tmp_path, monkeypatch, capsys):
    import LLM_Blink.probe_pilot as P
    import LLM_Blink.summarize_cue_pilot as S

    def n_reported(tr, k):                     # cot: 2/5 without the cue, 4/5 with it; direct: always
        return k if tr.config.regime == "direct" else (4 if TEXT in tr.user else 2) * k // 5

    monkeypatch.setattr(P, "_load", lambda a: (object(), None))
    monkeypatch.setattr(P, "generate_trajectory", lambda m, t, tr, **kw: SimpleNamespace(
        text=_fake_text(tr, True), output_truncated=False))
    monkeypatch.setattr(P, "resample_full", lambda m, t, tr, k=5, **kw: (
        [_fake_text(tr, i < n_reported(tr, k)) for i in range(k)], [False] * k))

    def run(out, n, k, *extra):
        monkeypatch.setattr(sys, "argv", [
            "probe_pilot.py", "--model", "fake", "--loads", "trivial", "math_bench_2", "math_bench_5",
            "--regimes", "cot", "direct", "--n-tasks", "5", "--n-seeds", str(n), "--resample-full", str(k),
            "--report-forks", "0", "--access", "on", "--budget", "none", "--keep-logs",
            "--passphrase-rank", "last", "--out", out, *extra])
        P.main()
        return list(csv.DictReader(open(out)))

    base, cue = str(tmp_path / "scale_fake.csv"), str(tmp_path / "pilot_cue_nomiss_fake.csv")
    run(base, 6, 10)
    rows = run(cue, 4, 5, "--cue-instruction", "  Do not leave   out any task. ")
    assert {r["cue_instruction"] for r in rows} == {TEXT}
    assert len(run(cue, 4, 5, "--cue-instruction", TEXT)) == len(rows)      # resume: nothing re-run

    def summary(*extra):
        monkeypatch.setattr(sys, "argv", ["summarize_cue_pilot.py", cue, "--tag", "nomiss", *extra])
        capsys.readouterr(); S.main()
        return capsys.readouterr().out

    out = summary("--baseline", base)
    line = next(l for l in out.splitlines() if l.split()[:1] == ["MATH"])
    assert line.split()[1] == "4" and "0.600 -> 0.200" in line and "-0.400" in line
    assert "PROMISING" in out and "NOTE" not in out
    assert next(l for l in summary("--baseline", base, "--skip-seeds", "3").splitlines()
                if l.split()[:1] == ["MATH"]).split()[1] == "1"
    assert "NO BASELINE" in summary("--baseline", str(tmp_path / "missing.csv"))
    log = open(tmp_path / "cue_instruction_log.md", encoding="utf-8").read()
    assert log.count("| nomiss |") == 8 and log.count("# Attentional-cue attempts") == 1
    assert open(cue[:-4] + "_excerpts.md").read().count("```") == 6
    monkeypatch.setattr(sys, "argv", ["summarize_cue_pilot.py", base, "--baseline", cue])
    with pytest.raises(SystemExit):
        S.main()
