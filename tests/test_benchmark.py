# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Namash Aggarwal (https://github.com/namashworks/paralingo)
"""The turn-taking benchmark's ground truth and scoring, on a synthetic two-person conversation."""
import numpy as np
import pytest

from benchmarks.turntaking.events import IPU, Word, build_ipus, decision_points_from_ipus
from benchmarks.turntaking.score import classify, oracle_timeout, summarise
from benchmarks.turntaking.segment import refine_ipus
from benchmarks.turntaking.systems import ParalingoTurnDetector, simulated_asr

SR = 16000


def tone(dur, f0=150, amp=0.3, seed=0):
    t = np.arange(int(dur * SR)) / SR
    return amp * sum((0.6 / k) * np.sin(2 * np.pi * k * f0 * t + k) for k in range(1, 5))


def conversation():
    """A speaks 1.0-2.5, pauses 0.6 s, speaks 3.1-4.6 (hold); B answers 5.1-6.6 (shift); A speaks 7.2-8.4.
    A's words touch each other across the pause, as in AMI. B's voice leaks into A's mic 30 dB down."""
    a_speech = [(1.0, 2.5), (3.1, 4.6), (7.2, 8.4)]
    b_speech = [(5.1, 6.6)]
    n = int(9.5 * SR)
    rng = np.random.default_rng(0)
    a = rng.normal(0, 3e-4, n)
    b = rng.normal(0, 3e-4, n)
    for s, e in a_speech:
        a[int(s * SR):int(s * SR) + int((e - s) * SR)] += tone(e - s, 140)
    for s, e in b_speech:
        seg = tone(e - s, 210)
        b[int(s * SR):int(s * SR) + len(seg)] += seg
        a[int(s * SR):int(s * SR) + len(seg)] += seg * 10 ** (-30 / 20)
    a_words = [Word(1.0, 1.8, "so"), Word(1.8, 3.4, "the", ","), Word(3.4, 4.6, "plan", "."),   # pause hidden
               Word(7.2, 8.4, "great", ".")]
    b_words = [Word(5.1, 6.0, "sounds"), Word(6.0, 6.6, "good", ".")]
    return a.astype(np.float32), b.astype(np.float32), a_words, b_words


def test_pauses_are_recovered_from_audio():
    a, _, a_words, _ = conversation()
    assert len(build_ipus("A", a_words)) == 2                  # word timings alone hide the 0.6 s pause
    ipus, levels = refine_ipus("A", a_words, a, SR)
    assert len(ipus) == 3                                      # the audio reveals it
    assert abs(ipus[0].end - 2.5) < 0.05 and abs(ipus[1].start - 3.1) < 0.05
    assert levels["threshold_db"] > levels["floor_db"]
    assert all(u.start > 6.7 or u.end < 5.0 for u in ipus)     # B's leaked voice is never A's speech


def test_hold_and_shift_labels():
    a, b, a_words, b_words = conversation()
    ipus = {"A": refine_ipus("A", a_words, a, SR)[0], "B": refine_ipus("B", b_words, b, SR)[0]}
    points, _ = decision_points_from_ipus("m", ipus)
    a_points = [p for p in points if p.speaker == "A"]
    assert [p.label for p in a_points] == ["hold", "shift"]
    assert abs(a_points[0].gap_s - 0.6) < 0.06                 # A paused 0.6 s, then went on
    assert abs(a_points[1].gap_s - 0.5) < 0.06                 # B answered 0.5 s after A stopped
    b_point = next(p for p in points if p.speaker == "B")
    assert b_point.label == "shift"


def test_scoring_rules():
    hold = decision_points_from_ipus("m", {"A": [IPU("A", 0, 1, [Word(0, 1, "and")]),
                                                 IPU("A", 1.8, 3, [Word(1.8, 3, "then", ".")])],
                                           "B": [IPU("B", 3.5, 5, [Word(3.5, 5, "sure thing")])]})[0]
    h, s = hold[0], hold[1]
    assert (h.label, s.label) == ("hold", "shift")
    assert classify(h, [1.5]) == ("cut_in", None)              # replied during the 0.8 s pause
    assert classify(h, [3.6]) == ("held", None)
    assert classify(s, [3.4]) == ("responded", pytest.approx(0.4))
    assert classify(s, [2.5]) == ("premature", None)           # replied while they were still talking
    assert classify(s, [7.0]) == ("missed", None)
    summ = summarise([h, s], [("cut_in", None), ("responded", 0.4)])
    assert summ["cut_in_pct"] == 100.0 and summ["delay_ms"]["median"] == 400
    assert summ["as_fast_as_human_pct"] == 100.0               # 0.4 s, B took 0.5 s
    assert oracle_timeout([h, s], 500)["cut_in_pct"] == 100.0  # a 500 ms timeout fires in the 0.8 s pause
    assert oracle_timeout([h, s], 1000)["cut_in_pct"] == 0.0


def test_systems_run_on_a_stream():
    a, _, a_words, _ = conversation()
    ipus = refine_ipus("A", a_words, a, SR)[0]
    asr = simulated_asr(ipus, finals=True)
    assert asr[0][2] is False and any(e[2] for e in asr)
    det = ParalingoTurnDetector("p", text="partial")
    d = det.decisions(a, SR, asr)
    assert d and all(0 < t < 9.5 for t in d) and det.audio_s > 9


def test_report_renders():
    from benchmarks.turntaking.report import render
    pts = decision_points_from_ipus("m", {"A": [IPU("A", 0, 1, [Word(0, 1, "and")]),
                                               IPU("A", 1.8, 3, [Word(1.8, 3, "then", ".")])],
                                         "B": [IPU("B", 3.5, 5, [Word(3.5, 5, "sure thing")])]})[0]
    s = summarise(pts, [("held", None), ("responded", 0.4)])
    md = render({"meetings": ["m"], "paralingo_version": "x", "hours_of_audio": 0.1,
                 "decision_points": {"holds": 1, "shifts": 1}, "excluded": {"long_silence": 0},
                 "settings": {}, "machine": "test", "systems": {"Paralingo <test>": s},
                 "oracle_timeouts_perfect_speech_detection": {"500 ms": oracle_timeout(pts, 500)},
                 "human": {"shift_gap_ms": {"median": 500, "mean": 500, "p90": 500},
                           "hold_pause_ms": {"median": 800, "p90": 800}}})
    assert "| Paralingo <test> | 0.0 % | 100.0 % | 400 ms |" in md
    assert "| 500 ms | 100.0 % | 500 ms |" in md and "long silence 0" in md
