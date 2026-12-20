# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Namash Aggarwal (https://github.com/namashworks/paralingo)
"""Turn-taking decision points from word timings (dataset-independent).

Each speaker's words are grouped into inter-pausal units (IPUs): stretches of speech with no silence of
``MIN_PAUSE_S`` or more. When a speaker's IPU ends and nobody else is talking, a voice agent listening to that
speaker must decide: reply, or keep listening? What happened next in the real conversation is the answer:

* **hold**: the same speaker went on talking first. Replying would have interrupted them.
* **shift**: another person took the floor first. Replying was right; the other person's actual start
  time shows how fast a human was.

Backchannels ("yeah", "mm-hmm") neither start nor take a turn, so they are ignored on both sides. Decision
points followed by more than ``MAX_GAP_S`` of silence are excluded as ambiguous (nobody spoke).
"""
from __future__ import annotations

from dataclasses import dataclass, field

MIN_PAUSE_S = 0.20          # silence that separates IPUs (a common choice in turn-taking research)
MAX_GAP_S = 3.0             # ignore decision points followed by longer mutual silence
BACKCHANNELS = {"yeah", "yes", "yep", "yup", "mm", "mm-hmm", "mmhmm", "mhm", "hmm", "uh-huh", "uh", "um", "okay",
                "ok", "right", "oh", "sure", "alright", "cool", "true", "exactly", "no", "nope", "ah", "aha",
                "i see", "uh huh", "yeah yeah", "okay okay"}


@dataclass
class Word:
    start: float
    end: float
    text: str
    punct: str = ""            # punctuation the transcriber put right after the word ("." "?" ",")


@dataclass
class IPU:
    speaker: str
    start: float
    end: float
    words: list[Word] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(w.text + w.punct for w in self.words)

    @property
    def backchannel(self) -> bool:
        toks = [w.text.lower().strip(".,?!") for w in self.words]
        return (self.end - self.start) < 1.0 and len(toks) <= 3 and \
            (" ".join(toks) in BACKCHANNELS or all(t in BACKCHANNELS for t in toks))


@dataclass
class DecisionPoint:
    meeting: str
    speaker: str
    ipu_start: float
    t_end: float               # when the speaker stopped (end of their last word)
    label: str                 # "hold" or "shift"
    next_self: float | None    # when this speaker spoke again
    next_other: float | None   # when someone else took the floor
    text: str                  # what the speaker said in this IPU (reference transcript)

    @property
    def gap_s(self) -> float:
        nxt = self.next_self if self.label == "hold" else self.next_other
        return float(nxt - self.t_end)


def build_ipus(speaker: str, words: list[Word], min_pause: float = MIN_PAUSE_S) -> list[IPU]:
    ipus: list[IPU] = []
    for w in sorted(words, key=lambda w: w.start):
        if w.end <= w.start:
            continue
        if ipus and w.start - ipus[-1].end < min_pause:
            ipus[-1].end = max(ipus[-1].end, w.end)
            ipus[-1].words.append(w)
        else:
            ipus.append(IPU(speaker, w.start, w.end, [w]))
    return ipus


def decision_points(meeting: str, words_by_speaker: dict[str, list[Word]], *, max_gap: float = MAX_GAP_S,
                    min_pause: float = MIN_PAUSE_S) -> tuple[list[DecisionPoint], dict[str, int]]:
    """Decision points from word timings alone (for corpora whose word times include pauses)."""
    return decision_points_from_ipus(meeting, {s: build_ipus(s, ws, min_pause) for s, ws in words_by_speaker.items()},
                                     max_gap=max_gap)


def decision_points_from_ipus(meeting: str, ipus: dict[str, list[IPU]], *,
                              max_gap: float = MAX_GAP_S) -> tuple[list[DecisionPoint], dict[str, int]]:
    """All hold/shift decision points of a conversation, plus counts of what was excluded and why."""
    substantive = {s: [u for u in us if not u.backchannel] for s, us in ipus.items()}
    excluded = {"backchannel": 0, "overlap": 0, "long_silence": 0, "end_of_recording": 0}
    points: list[DecisionPoint] = []
    for spk, units in ipus.items():
        others = [u for s, us in substantive.items() if s != spk for u in us]
        others.sort(key=lambda u: u.start)
        for i, u in enumerate(units):
            if u.backchannel:
                excluded["backchannel"] += 1
                continue
            t = u.end
            if any(o.start < t < o.end for o in others):        # someone else already holds the floor
                excluded["overlap"] += 1
                continue
            nxt_self = next((v.start for v in units[i + 1:] if not v.backchannel), None)
            nxt_other = next((o.start for o in others if o.start >= t), None)
            cands = [x for x in (nxt_self, nxt_other) if x is not None]
            if not cands:
                excluded["end_of_recording"] += 1
                continue
            first = min(cands)
            if first - t > max_gap:
                excluded["long_silence"] += 1
                continue
            label = "hold" if nxt_self is not None and nxt_self == first else "shift"
            points.append(DecisionPoint(meeting, spk, u.start, t, label, nxt_self, nxt_other, u.text))
    points.sort(key=lambda p: (p.speaker, p.t_end))
    return points, excluded
