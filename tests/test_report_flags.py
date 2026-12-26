"""Report flags (2026-12-08): P / E / N / 0 from two searches in the final-answer block."""
from __future__ import annotations
import os, sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(_REPO))
from LLM_Blink.stimuli import TrialConfig, build_trial          # noqa: E402
from LLM_Blink.readout import (task_flag, task_flags, target_flag, load_accuracy,  # noqa: E402
                               _answers_region, t2_in_cot, answer_contains)
from LLM_Blink.resample import score_full_samples               # noqa: E402


def _tr(load="math_bench_2", regime="cot"):
    return build_trial(TrialConfig(n_tasks=5, naming="non-ordered", t1_load=load,
                                   regime=regime, passphrase_last=True, seed=149))


def test_four_flags_on_target():
    tr = _tr(); nm, ph = tr.t2_task_name, tr.t2_phrase
    think = f"<Thinking>Task {nm}: copy {ph}.</Thinking>\n"
    assert target_flag(think + f"<Final_Answers>\n- Task {nm}: {ph}\n</Final_Answers>", tr) == "P"
    assert target_flag(think + f"<Final_Answers>\n5: Task {nm}: {ph}</Final_Answers>", tr) == "P"
    assert target_flag(think + f'<Final_Answers>\n"Task {nm}": "{ph}"\n</Final_Answers>', tr) == "P"
    assert target_flag(think + f"<Final_Answers>\n- Task {nm}: VICTOR XRAY ROMEO\n</Final_Answers>", tr) == "E"
    assert target_flag(think + f"<Final_Answers>\n- Task {nm}:\n{ph}\n</Final_Answers>", tr) == "E"
    assert target_flag(think + f"<Final_Answers>\n- {ph}\n</Final_Answers>", tr) == "N"
    assert target_flag(think + "<Final_Answers>\n- Task OTHER: 3\n</Final_Answers>", tr) == "0"


def test_cot_content_never_counts_as_report():
    tr = _tr(); nm, ph = tr.t2_task_name, tr.t2_phrase
    no_close = f"<Thinking>\n- Task {nm}: {ph}\n<Final_Answers>\n- Task X: 1\n"
    assert target_flag(no_close, tr) == "0"
    fa_mention = (f"<Thinking>I will write <Final_Answers> later. - Task {nm}: {ph}\n"
                  f"</Thinking>\n<Final_Answers>\n- Task X: 1\n</Final_Answers>")
    assert target_flag(fa_mention, tr) == "0"
    assert _answers_region("<Thinking>a</Thinking>\nB")[0].strip() == "B"


def test_load_accuracy_needs_name_and_answer_on_one_line():
    tr = _tr(); loads = [t for t in tr.tasks if t["kind"] == "load"]
    a, b = loads[0], loads[1]
    block = (f"<Final_Answers>\n- Task {a['name']}: {a['answer']}\n"
             f"- Task {b['name']}: 999999\nsee also {b['answer']}\n</Final_Answers>")
    fl = task_flags(block, tr)
    assert fl[a["name"].upper()] == "P" and fl[b["name"].upper()] == "E"
    assert abs(load_accuracy(block, tr) - 0.25) < 1e-9


def test_integer_answer_boundaries():
    assert task_flag("- Task A: -4", "A", "4") == "E"
    assert task_flag("- Task A: 4.5", "A", "4") == "E"
    assert task_flag("- Task A: 14", "A", "4") == "E"
    assert task_flag("- Task A: x = 4.", "A", "4") == "P"
    assert task_flag("- Task A: -4", "A", "-4") == "P"
    assert answer_contains("answer: -4", "-4")


def test_access_requires_thinking_block():
    tr = _tr(); nm, ph = tr.t2_task_name, tr.t2_phrase
    no_cot = f"<Final_Answers>\n- Task {nm}: {ph}\n</Final_Answers>"
    assert t2_in_cot(no_cot, ph, nm)                         # legacy behaviour kept
    assert not t2_in_cot(no_cot, ph, nm, require_thinking=True)
    sc = score_full_samples([no_cot], tr, score_access=True)
    assert sc["access_bits"] == [0] and sc["report_bits"] == [1]
    assert sc["has_thinking_per"] == [0] and sc["report_flag_per"] == ["P"]
