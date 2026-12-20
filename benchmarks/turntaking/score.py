# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Namash Aggarwal (https://github.com/namashworks/paralingo)
"""Scoring turn-taking decisions against what happened in the conversation.

For each decision point (a speaker stopped and nobody else was talking):

* **hold** (they went on): a decision before they resumed is a **cut-in**: the agent would have interrupted.
* **shift** (someone else took the floor): the first decision within ``HORIZON_S`` is the agent's
  **response**; its delay is measured from when the speaker stopped. No decision in time is a **miss**.

A decision while the speaker is still talking (more than ``TOLERANCE_S`` before their last word ends) is
**premature** and counts as an interruption in both cases.
"""
from __future__ import annotations

import bisect
import math

import numpy as np

from .events import DecisionPoint

HORIZON_S = 3.0
TOLERANCE_S = 0.10      # timing slack between the annotation-derived speech end and the detector's
BOOTSTRAP = 1000


def classify(p: DecisionPoint, decisions: list[float]) -> tuple[str, float | None]:
    """('cut_in' | 'held' | 'responded' | 'premature' | 'missed', delay_s for responses)."""
    i = bisect.bisect_left(decisions, p.ipu_start + 0.3)
    premature = i < len(decisions) and decisions[i] < p.t_end - TOLERANCE_S
    if p.label == "hold":
        limit = p.next_self
    else:
        limit = min(p.t_end + HORIZON_S, p.next_self if p.next_self is not None else math.inf)
    j = bisect.bisect_left(decisions, p.t_end - TOLERANCE_S)
    first = decisions[j] if j < len(decisions) and decisions[j] < limit else None
    if p.label == "hold":
        return ("cut_in" if premature or first is not None else "held"), None
    if premature:
        return "premature", None
    if first is None:
        return "missed", None
    return "responded", max(0.0, first - p.t_end)


def _ci(values: np.ndarray, stat, rng: np.random.Generator, scale: float = 1.0, nd: int = 1) -> list[float] | None:
    """95 % bootstrap confidence interval (resampling decision points), or None with fewer than 2 values."""
    if len(values) < 2:
        return None
    boots = [stat(values[rng.integers(0, len(values), len(values))]) for _ in range(BOOTSTRAP)]
    return [round(scale * float(np.percentile(boots, 2.5)), nd), round(scale * float(np.percentile(boots, 97.5)), nd)]


def summarise(points: list[DecisionPoint], outcomes: list[tuple[str, float | None]], seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    holds = np.array([o[0] == "cut_in" for p, o in zip(points, outcomes) if p.label == "hold"], float)
    shift_out = [(o, p) for p, o in zip(points, outcomes) if p.label == "shift"]
    delays = np.array([o[1] for o, _ in shift_out if o[0] == "responded"], float) * 1000
    before_human = np.array([o[1] <= p.gap_s for o, p in shift_out if o[0] == "responded"], float)
    n_s = max(len(shift_out), 1)
    return {
        "holds": int(len(holds)),
        "cut_in_pct": round(100 * float(holds.mean()), 1) if len(holds) else None,
        "cut_in_pct_ci95": _ci(holds, np.mean, rng, 100.0),
        "shifts": len(shift_out),
        "responded_pct": round(100 * len(delays) / n_s, 1),
        "premature_pct": round(100 * sum(o[0] == "premature" for o, _ in shift_out) / n_s, 1),
        "missed_pct": round(100 * sum(o[0] == "missed" for o, _ in shift_out) / n_s, 1),
        "delay_ms": ({"median": round(float(np.median(delays))), "mean": round(float(delays.mean())),
                      "p90": round(float(np.percentile(delays, 90))),
                      "median_ci95": _ci(delays, np.median, rng, 1.0, 0)} if len(delays) else None),
        "as_fast_as_human_pct": round(100 * float(before_human.mean()), 1) if len(before_human) else None,
    }


def human_reference(points: list[DecisionPoint]) -> dict:
    gaps = np.array([p.gap_s for p in points if p.label == "shift"]) * 1000
    pauses = np.array([p.gap_s for p in points if p.label == "hold"]) * 1000
    return {"shift_gap_ms": {"median": round(float(np.median(gaps))), "mean": round(float(gaps.mean())),
                             "p90": round(float(np.percentile(gaps, 90)))} if len(gaps) else None,
            "hold_pause_ms": {"median": round(float(np.median(pauses))), "p90": round(float(np.percentile(pauses, 90)))}
            if len(pauses) else None}


def oracle_timeout(points: list[DecisionPoint], ms: int) -> dict:
    """A fixed timeout with perfect speech detection (from the annotations): the best a timeout can do."""
    outs = []
    for p in points:
        if p.label == "hold":
            outs.append(("cut_in" if p.gap_s * 1000 >= ms else "held", None))
        else:
            outs.append(("responded", ms / 1000) if ms / 1000 < HORIZON_S else ("missed", None))
    return summarise(points, outs)
