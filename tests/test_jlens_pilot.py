"""Positions and measures of jlens_pilot.py (offline; skipped without torch)."""
import os, sys

import numpy as np
import pytest

pytest.importorskip("torch")
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(_REPO))
from LLM_Blink.jlens_pilot import positions, score, token_before, usable  # noqa: E402

LOAD, HIT = "Packet 03 is Task YODEL: 4.\n", "Packet 14 is Task TROMBONE: copy.\n"


def _text(cot, fa):
    return ("<Thinking>\n" + LOAD + (HIT if cot else "") + "</Thinking>\n<Final_Answers>\n- Task YODEL: 4\n"
            + ("- Task TROMBONE: A B C\n" if fa else "") + "</Final_Answers>")


@pytest.mark.parametrize("cot", [False, True])
@pytest.mark.parametrize("fa", [False, True])
def test_positions(cot, fa):
    t = _text(cot, fa)
    p = {k: t[v:] for k, v in positions(t, "TROMBONE").items()}
    assert usable(t, 0) and not usable(t, 1) and not usable(t.replace("</Thinking>\n", ""), 0)
    assert set(p) == {"cot_start", "fa_start", "cot_close", "fa_close"} | ({"cot_task", "cot_line", "cot_name"} if cot else {"cot_end"}) \
        | ({"fa_task", "fa_line", "fa_name"} if fa else {"fa_end"})
    assert p["cot_start"].startswith("Packet 03") and p["fa_start"].startswith("- Task YODEL")
    assert p["cot_close"].startswith("</Thinking>") and p["fa_close"].startswith("</Final_Answers>")
    if cot:
        assert p["cot_name"].startswith(" TROMBONE: copy")
        assert p["cot_task"].startswith("Task TROMBONE") and p["cot_line"].startswith("Packet 14")
    else:
        assert p["cot_end"].startswith("</Thinking>")
    if fa:
        assert p["fa_task"].startswith("Task TROMBONE: A") and p["fa_line"].startswith("- Task TROMBONE")
    else:
        assert p["fa_end"].startswith("</Final_Answers>")


def test_count_line():
    t = _text(False, False).replace("</Thinking>", "I found 4 tasks in this stream.\n</Thinking>")
    assert t[positions(t, "TROMBONE")["cot_count"]:].startswith("I found 4 tasks")


def test_token_before():
    off = np.array([[0, 3], [3, 7], [7, 8], [8, 12]])
    assert [token_before(off, c) for c in (3, 7, 9, 12)] == [0, 1, 2, 3]


def test_score():
    w = dict(target=5, others=[4, 6], absent=[0, 1, 2], stop=7, content=[3, 4], last=[2, 6])
    r = score(np.arange(8.), w)
    assert (r["rank_target"], r["rank_stop"], r["rank_absent"], r["rank_content"], r["rank_last"]) == (3, 1, 7, 4, 2)
    assert (r["order_target"], r["n_names"], r["d_stop"], r["d_others"]) == (2, 3, -2., 0.)
