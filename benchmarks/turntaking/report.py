# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Namash Aggarwal (https://github.com/namashworks/paralingo)
"""Write a Markdown report from a ``run.py`` result file.

    python benchmarks/turntaking/report.py benchmarks/results/ami-sample.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _ci(v, fmt: str = "g") -> str:
    if not v or v[0] == v[1]:
        return ""
    return f" ({v[0]:{fmt}}-{v[1]:{fmt}})"


def row(name: str, s: dict) -> str:
    d = s.get("delay_ms") or {}
    return (f"| {name} | {s['cut_in_pct']:.1f} %{_ci(s.get('cut_in_pct_ci95'), '.1f')} | {s['responded_pct']:.1f} % | "
            f"{d.get('median', '–')} ms{_ci(d.get('median_ci95'))} | {d.get('p90', '–')} ms | "
            f"{s['as_fast_as_human_pct'] if s.get('as_fast_as_human_pct') is not None else '–'} % |")


def render(r: dict) -> str:
    h = r["human"]
    dp = r["decision_points"]
    lines = [
        f"# Turn-taking on real conversations: AMI ({', '.join(r['meetings'])})",
        "",
        f"Paralingo {r['paralingo_version']}. {r['hours_of_audio']} hours of headset audio, "
        f"{dp['holds']} holds and {dp['shifts']} shifts scored (after the 30 % calibration part of each meeting). "
        "Method: [benchmarks/README.md](../README.md).",
        "",
        "| System | Cut-ins at holds (95 % CI) | Responded at shifts | Median delay (95 % CI) | 90th pct delay | "
        "As fast as the human |",
        "|---|---|---|---|---|---|",
    ]
    lines += [row(n, s) for n, s in r["systems"].items()]
    lines += ["", "Fixed timeouts with **perfect** speech detection (from the annotations), the best a timeout can do:", "",
              "| Timeout | Cut-ins at holds | Delay |", "|---|---|---|"]
    lines += [f"| {k} | {s['cut_in_pct']:.1f} % | {k} |" for k, s in r["oracle_timeouts_perfect_speech_detection"].items()]
    lines += ["",
              f"**Humans** in these meetings took the floor a median **{h['shift_gap_ms']['median']} ms** after the "
              f"previous speaker stopped (mean {h['shift_gap_ms']['mean']} ms, 90th percentile "
              f"{h['shift_gap_ms']['p90']} ms). Pauses within a turn (holds) had a median of "
              f"{h['hold_pause_ms']['median']} ms and a 90th percentile of {h['hold_pause_ms']['p90']} ms.",
              "",
              f"Excluded decision points: {', '.join(f'{k.replace(chr(95), chr(32))} {v}' for k, v in r['excluded'].items())}.",
              "",
              f"Settings: {json.dumps(r['settings'])}. {r['machine']}.",
              ""]
    return "\n".join(lines)


def main(path: str) -> int:
    r = json.loads(Path(path).read_text("utf-8"))
    out = Path(path).with_suffix(".md")
    out.write_text(render(r), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
