# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Namash Aggarwal (https://github.com/namashworks/paralingo)
"""Paralingo turn-taking benchmark on real conversations (AMI Meeting Corpus).

    python benchmarks/turntaking/run.py --data C:/data/ami --meetings sample --out benchmarks/results

Steps for each meeting: load the word annotations and each participant's headset audio; recover pauses from
the audio (``segment.py``); find hold/shift decision points (``events.py``); stream every participant's
audio through every system; score (``score.py``).

Personalisation: the first ``--calibrate`` fraction of each meeting is used only to learn each speaker's
usual pause length (as Paralingo learns it from earlier calls). All systems are scored on the rest.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmarks.turntaking import ami, score  # noqa: E402
from benchmarks.turntaking.events import MAX_GAP_S, MIN_PAUSE_S, decision_points_from_ipus  # noqa: E402
from benchmarks.turntaking.segment import refine_ipus  # noqa: E402
from benchmarks.turntaking.systems import ASR_LAG_S, default_systems, simulated_asr  # noqa: E402
from paralingo import __version__  # noqa: E402
from paralingo.audio import load_wav  # noqa: E402

SR = 16000


def _load(path: Path) -> np.ndarray:
    x, sr = load_wav(path)
    if sr != SR:
        raise ValueError(f"{path.name}: expected {SR} Hz, got {sr}")
    return x.astype(np.float32)


def prepare_meeting(data: Path, meeting: str) -> dict:
    chans, words = ami.load_meeting(data, meeting)
    ipus, levels, dur = {}, {}, 0.0
    for c in chans:
        x = _load(c.audio)
        dur = max(dur, len(x) / SR)
        ipus[c.speaker], levels[c.speaker] = refine_ipus(c.speaker, words[c.speaker], x, SR)
    points, excluded = decision_points_from_ipus(meeting, ipus)
    return {"meeting": meeting, "channels": chans, "ipus": ipus, "points": points, "excluded": excluded,
            "duration_s": dur, "levels": levels}


def personal_pause(points, speaker: str, cutoff: float) -> float | None:
    """Each speaker's long pause (90th percentile of their pauses within a turn) from the calibration part."""
    pauses = sorted(p.gap_s for p in points if p.speaker == speaker and p.label == "hold" and p.t_end < cutoff)
    return float(pauses[int(0.9 * (len(pauses) - 1))]) if len(pauses) >= 5 else None


def run_channel(args) -> dict:
    audio_path, ipus, pause_s = args
    x = _load(audio_path)
    transcript = simulated_asr(ipus, finals=True)
    out, cpu = {}, {}
    for sysm in default_systems():
        if sysm.personal:
            sysm.personal_pause_s = pause_s
        out[sysm.name] = sysm.decisions(x, SR, transcript)
        cpu[sysm.name] = (sysm.cpu_s, sysm.audio_s)
    return {"decisions": out, "cpu": cpu}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--meetings", default="sample", help="sample, dev, test, or a comma-separated list")
    ap.add_argument("--calibrate", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "results")
    a = ap.parse_args(argv)
    meetings = ami.SPLITS.get(a.meetings) or (ami.SAMPLE if a.meetings == "sample" else a.meetings.split(","))
    t0 = time.time()
    prepared = [prepare_meeting(a.data, m) for m in meetings]
    jobs, keys = [], []
    for pm in prepared:
        cut = a.calibrate * pm["duration_s"]
        for c in pm["channels"]:
            jobs.append((c.audio, pm["ipus"][c.speaker], personal_pause(pm["points"], c.speaker, cut)))
            keys.append((pm["meeting"], c.speaker))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        results = list(ex.map(run_channel, jobs))

    eval_points = [p for pm in prepared for p in pm["points"] if p.t_end >= a.calibrate * pm["duration_s"]]
    by_key = dict(zip(keys, results))
    names = list(results[0]["decisions"])
    systems = {}
    for name in names:
        outcomes = [score.classify(p, sorted(by_key[(p.meeting, p.speaker)]["decisions"][name])) for p in eval_points]
        cpu = sum(r["cpu"][name][0] for r in results)
        aud = sum(r["cpu"][name][1] for r in results)
        systems[name] = {**score.summarise(eval_points, outcomes), "real_time_factor": round(cpu / aud, 4)}
    oracle = {f"{ms} ms": score.oracle_timeout(eval_points, ms) for ms in (500, 700, 1000)}
    report = {
        "benchmark": "paralingo-turn-taking/ami", "paralingo_version": __version__, "meetings": meetings,
        "hours_of_audio": round(sum(pm["duration_s"] * len(pm["channels"]) for pm in prepared) / 3600, 2),
        "decision_points": {"holds": sum(p.label == "hold" for p in eval_points),
                            "shifts": sum(p.label == "shift" for p in eval_points)},
        "excluded": {k: sum(pm["excluded"][k] for pm in prepared) for k in prepared[0]["excluded"]},
        "settings": {"min_pause_s": MIN_PAUSE_S, "max_gap_s": MAX_GAP_S, "asr_lag_s": ASR_LAG_S,
                     "horizon_s": score.HORIZON_S, "calibration_fraction": a.calibrate},
        "human": score.human_reference(eval_points),
        "systems": systems,
        "oracle_timeouts_perfect_speech_detection": oracle,
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "wall_time_s": round(time.time() - t0, 1),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f"ami-{a.meetings if a.meetings in ('sample', 'dev', 'test') else 'custom'}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("decision_points", "human")}, indent=1))
    for name, s in systems.items():
        print(f"{name:45s} cut-in {s['cut_in_pct']:5.1f}%  responded {s['responded_pct']:5.1f}%  "
              f"delay median {s['delay_ms']['median'] if s['delay_ms'] else '-'} ms  "
              f"as fast as human {s['as_fast_as_human_pct']}%")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
