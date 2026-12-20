# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Namash Aggarwal (https://github.com/namashworks/paralingo)
"""Turn-taking systems under test.

A system listens to one speaker's audio stream (and, optionally, a live transcript) and returns the times at
which it would have taken the turn. To benchmark your own end-of-turn detector, implement ``System``::

    class MyDetector:
        name = "my-detector"
        def decisions(self, audio, sr, transcript):   # transcript: [(time_s, text, is_final), ...]
            ...                                       # stream audio through your model
            return [t1, t2, ...]                      # seconds from the start of the stream

and pass it to ``run.evaluate``.
"""
from __future__ import annotations

import time
from typing import Protocol

import numpy as np

from paralingo.realtime import TurnConfig, TurnDetector

from .events import IPU

ASR_LAG_S = 0.30          # streaming ASR text arrives this long after the words are spoken
CHUNK_S = 0.020           # audio arrives in 20 ms chunks, as from a microphone or WebRTC


class System(Protocol):
    name: str

    def decisions(self, audio: np.ndarray, sr: int, transcript: list[tuple[float, str, bool]]) -> list[float]:
        ...


def simulated_asr(ipus: list[IPU], *, finals: bool, lag: float = ASR_LAG_S) -> list[tuple[float, str, bool]]:
    """A streaming transcript built from the reference words: a growing partial (no punctuation) after each
    word, and, with ``finals``, the punctuated sentence after the speech segment, each ``lag`` seconds late.
    This is an optimistic ASR: the words themselves are always right."""
    events: list[tuple[float, str, bool]] = []
    for u in ipus:
        so_far: list[str] = []
        for w in u.words:
            so_far.append(w.text)
            events.append((w.end + lag, " ".join(so_far), False))
        if finals:
            events.append((u.end + lag, u.text, True))
    events.sort(key=lambda e: e[0])
    return events


class ParalingoTurnDetector:
    """Paralingo's real-time detector (``paralingo.realtime.TurnDetector``) with its default settings."""

    def __init__(self, name: str, *, text: str | None = "partial", threshold: float | None = None,
                 fixed_timeout_s: float | None = None, personal: bool = False) -> None:
        """``text``: None (audio only), "partial" (live words, no punctuation: realistic) or "final" (also the
        punctuated sentence 300 ms after each speech segment: optimistic). ``personal``: calibrate the pause
        length to the speaker, as Paralingo does from a speaker's profile."""
        self.name, self.text, self.personal = name, text, personal
        self.threshold, self.fixed_timeout_s = threshold, fixed_timeout_s
        self.personal_pause_s: float | None = None
        self.cpu_s = self.audio_s = 0.0

    def decisions(self, audio: np.ndarray, sr: int, transcript: list[tuple[float, str, bool]]) -> list[float]:
        cfg = TurnConfig()
        if self.threshold is not None:
            cfg.threshold = self.threshold
        cfg.fixed_timeout_s = self.fixed_timeout_s
        det = TurnDetector(sr, cfg, language="en", personal_pause_s=self.personal_pause_s)
        chunk = int(CHUNK_S * sr)
        pending = [e for e in transcript if self.text == "final" or not e[2]] if self.text else []
        out: list[float] = []
        t0 = time.perf_counter()
        for i in range(0, len(audio), chunk):
            for ev in det.push_audio(audio[i:i + chunk]):
                if ev.type == "end_of_turn":
                    out.append(ev.t)
            while pending and pending[0][0] <= det.now:
                _, text, final = pending.pop(0)
                det.push_transcript(text, is_final=final, language="en")
        self.cpu_s += time.perf_counter() - t0
        self.audio_s += len(audio) / sr
        return out


def fixed_timeout(ms: int) -> ParalingoTurnDetector:
    """The common baseline: reply after a fixed silence, using the same speech detector as Paralingo."""
    return ParalingoTurnDetector(f"Fixed {ms} ms silence timeout", text=None, fixed_timeout_s=ms / 1000)


def default_systems() -> list[ParalingoTurnDetector]:
    return [
        fixed_timeout(500), fixed_timeout(700), fixed_timeout(1000),
        ParalingoTurnDetector("Paralingo, audio only", text=None),
        ParalingoTurnDetector("Paralingo + live words", text="partial"),
        ParalingoTurnDetector("Paralingo + live words, threshold 0.8", text="partial", threshold=0.8),
        ParalingoTurnDetector("Paralingo + live words + final sentences", text="final"),
        ParalingoTurnDetector("Paralingo + live words, personalised", text="partial", personal=True),
    ]
