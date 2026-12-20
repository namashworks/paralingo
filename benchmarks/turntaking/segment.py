# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Namash Aggarwal (https://github.com/namashworks/paralingo)
"""Recover pauses from audio when a corpus' word timings don't show them.

In the AMI manual annotations, 92-95 % of consecutive words touch (the next word starts exactly where the
previous one ends), so silences are absorbed into word durations and pauses can't be read from the timings.
This module finds them in the speaker's own close-talking microphone, constrained by the annotations:

1. Frame energy (25 ms windows, 10 ms hop).
2. A speech threshold set from this channel: at least 10 dB above its noise floor (5th percentile of all
   frames) and no more than 25 dB below the speaker's own loud speech (90th percentile of frames inside
   their annotated words).
3. Speech = frames above the threshold *inside the speaker's annotated words* (padded by 50 ms), so other
   people's voices leaking into the microphone are never counted as this speaker.
4. Speech separated by less than ``MIN_PAUSE_S`` is joined; islands shorter than 80 ms are dropped.
5. Each word is assigned to the speech segment it overlaps most.
"""
from __future__ import annotations

import numpy as np

from .events import IPU, MIN_PAUSE_S, Word

HOP_S, WIN_S = 0.010, 0.025


def frame_db(x: np.ndarray, sr: int) -> np.ndarray:
    hop, win = int(HOP_S * sr), int(WIN_S * sr)
    n = max(0, (len(x) - win) // hop + 1)
    if n == 0:
        return np.zeros(0)
    cs = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])   # running sum: O(n) memory
    starts = hop * np.arange(n)
    return 10 * np.log10((cs[starts + win] - cs[starts]) / win + 1e-12)


def refine_ipus(speaker: str, words: list[Word], x: np.ndarray, sr: int,
                min_pause: float = MIN_PAUSE_S) -> tuple[list[IPU], dict[str, float]]:
    db = frame_db(x, sr)
    n = len(db)
    t = np.arange(n) * HOP_S + WIN_S / 2
    in_words = np.zeros(n, bool)
    for w in words:
        a, b = int((w.start - 0.05) / HOP_S), int(np.ceil((w.end + 0.05) / HOP_S))
        in_words[max(0, a):min(n, b)] = True
    if not words or not in_words.any():
        return [], {}
    floor = float(np.percentile(db, 5))
    own = float(np.percentile(db[in_words], 90))
    thr = max(floor + 10.0, own - 25.0)
    speech = (db > thr) & in_words
    # join short gaps, drop tiny islands
    runs = _runs(speech)
    joined: list[list[int]] = []
    for a, b in runs:
        if joined and (a - joined[-1][1]) * HOP_S < min_pause:
            joined[-1][1] = b
        else:
            joined.append([a, b])
    segs = [(t[a] - WIN_S / 2, t[b - 1] + WIN_S / 2) for a, b in joined if (b - a) * HOP_S >= 0.08]
    ipus = [IPU(speaker, s, e, []) for s, e in segs]
    if not ipus:
        return [], {"floor_db": floor, "own_db": own, "threshold_db": thr}
    starts = np.array([u.start for u in ipus])
    for w in words:
        ov = [max(0.0, min(w.end, u.end) - max(w.start, u.start)) for u in ipus]
        k = int(np.argmax(ov)) if max(ov) > 0 else int(np.clip(np.searchsorted(starts, w.start) - 1, 0, len(ipus) - 1))
        ipus[k].words.append(w)
    ipus = [u for u in ipus if u.words]
    for u in ipus:
        u.words.sort(key=lambda w: w.start)
    return ipus, {"floor_db": round(floor, 1), "own_db": round(own, 1), "threshold_db": round(thr, 1)}


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))
