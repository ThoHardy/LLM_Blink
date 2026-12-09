"""Shared exclusion rules for Campaign-A style CSVs (FIELDS_FULL schema).

Every summary of report, access or load accuracy goes through ``trial_rate``, so
the rules are applied the same way everywhere:

* truncated draws (``trunc_per`` = 1, budget spent without ``</Final_Answers>``)
  are always left out; a CSV without ``trunc_per`` drops whole trials with
  ``n_truncated_samples`` > 0 instead;
* ``require_thinking=True`` also leaves out draws with no ``<Thinking>`` block
  (``has_thinking_per`` = 0), for CoT rows; Direct rows are never filtered on it.

A trial with no kept draw gets NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def per_draw(cell) -> np.ndarray:
    """';'-joined per-draw values -> float array (empty field -> NaN)."""
    if cell is None or (isinstance(cell, float) and np.isnan(cell)) or str(cell) == "":
        return np.array([], dtype=float)
    return np.array([float(x) if x != "" else np.nan for x in str(cell).split(";")])


def keep_mask(row, require_thinking: bool = False) -> np.ndarray | None:
    """Boolean mask of the draws kept in one CSV row, or None to drop the row."""
    k = int(row["k"])
    keep = np.ones(k, dtype=bool)
    if "trunc_per" in row and str(row.get("trunc_per", "")) not in ("", "nan"):
        keep &= per_draw(row["trunc_per"]) == 0
    elif float(row.get("n_truncated_samples", 0) or 0) > 0:
        return None
    if require_thinking and row.get("regime") == "cot" and "has_thinking_per" in row \
            and str(row.get("has_thinking_per", "")) not in ("", "nan"):
        keep &= per_draw(row["has_thinking_per"]) == 1
    return keep


def trial_rate(df: pd.DataFrame, col: str, require_thinking: bool = False) -> pd.Series:
    """Per-trial mean of a per-draw column over the kept draws."""
    out = []
    for _, row in df.iterrows():
        keep = keep_mask(row, require_thinking)
        vals = per_draw(row[col])
        if keep is None or len(vals) != len(keep) or not keep.any():
            out.append(np.nan)
        else:
            out.append(float(np.nanmean(vals[keep])) if np.isfinite(vals[keep]).any() else np.nan)
    return pd.Series(out, index=df.index, dtype=float)
