# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Namash Aggarwal (https://github.com/namashworks/paralingo)
"""Speech Report: a human-readable summary of a speaker's profile for speech-language pathologists, doctors
and other experts.

One self-contained HTML file (no scripts, no external files): it opens in any browser, works offline and
prints to PDF. It shows each measure against the person's own baseline and commonly cited reference values,
trends across sessions, non-diagnostic screening signals (only with consent), and how everything was
measured. All text from the profile is HTML-escaped.
"""
from __future__ import annotations

import html
import math
from collections import Counter
from typing import Any

import numpy as np

from . import reasoning as R
from .lang import get_pack

e = html.escape

# Numbered references shown in the Methods section.
REFERENCES = {
    1: "Baken RJ, Orlikoff RF (2000). Clinical Measurement of Speech and Voice, 2nd ed. Singular.",
    2: "Teixeira JP, Oliveira C, Lopes C (2013). Vocal acoustic analysis: jitter, shimmer and HNR parameters. "
       "Procedia Technology 9:1112-1122. Thresholds for sustained vowels (MDVP).",
    3: "Ambrose NG, Yairi E (1999). Normative disfluency data for early childhood stuttering. "
       "J Speech Lang Hear Res 42(4):895-909. About 3 stuttering-like disfluencies per 100 syllables is a "
       "commonly used screening cut-off.",
    4: "Typical speaking and articulation rates per language: see the Paralingo language packs and "
       "docs/languages.md (Pellegrino, Coupe & Marsico 2011; Kim 2018).",
    5: "Paralingo validation against Praat 6.1 on 1,440 RAVDESS recordings: validation/RESULTS.md in the "
       "Paralingo repository.",
}

# metric, label, unit, decimals, reference text (with reference numbers), note
GROUPS: list[tuple[str, list[tuple[str, str, str, int, str]]]] = [
    ("Voice", [
        ("f0_mean_hz", "Average pitch (F0)", "Hz", 0, "adult women ~165-255, men ~85-155 [1]"),
        ("jitter_local_pct", "Jitter (local)", "%", 2, "< 1.04 for sustained vowels [2]; higher in connected speech"),
        ("shimmer_local_pct", "Shimmer (local)", "%", 2, "< 3.81 for sustained vowels [2]; higher in connected speech"),
        ("hnr_db", "Harmonics-to-noise ratio", "dB", 1, "> 20 for sustained vowels [2]; lower in connected speech"),
        ("rms_dbfs_mean", "Loudness (recording level)", "dBFS", 1, "depends on microphone; compare with baseline"),
    ]),
    ("Prosody", [
        ("f0_std_semitones", "Pitch variability", "semitones", 2, "compare with baseline; tone languages are higher"),
        ("f0_range_semitones", "Pitch range", "semitones", 1, "compare with baseline"),
    ]),
    ("Rate and pauses", [
        ("articulation_rate_sps", "Articulation rate", "syll/s", 2, "{artic}"),
        ("pace_ratio", "Speaking rate vs typical for the language", "x typical", 2, "1.00 = typical [4]"),
        ("pause_ratio", "Time spent pausing", "share of turn", 2, "compare with baseline"),
        ("mean_pause_s", "Mean pause length", "s", 2, "compare with baseline"),
        ("response_latency_s", "Response latency", "s", 2, "compare with baseline"),
    ]),
    ("Fluency", [
        ("stuttering_like_per_100_syllables", "Stuttering-like disfluencies", "per 100 syll", 2, "about 3 or more: screening cut-off [3]"),
        ("total_disfluency_per_100w", "All disfluencies", "per 100 words", 1, "compare with baseline"),
        ("filler_rate_per_100w", "Fillers (um, 嗯, えーと...)", "per 100 words", 1, "compare with baseline"),
    ]),
    ("Language and affect", [
        ("type_token_ratio", "Vocabulary variety (type-token ratio)", "", 2, "depends on turn length"),
        ("hedge_rate_per_100w", "Hedging (maybe, I think...)", "per 100 words", 1, "compare with baseline"),
        ("arousal", "Vocal arousal (estimated)", "-1 to 1", 2, "estimate, not a measurement"),
        ("valence", "Positivity of words (estimated)", "-1 to 1", 2, "estimate, not a measurement"),
    ]),
]
TREND_CHARTS = [("f0_mean_hz", "Average pitch (Hz)"), ("f0_std_semitones", "Pitch variability (semitones)"),
                ("articulation_rate_sps", "Articulation rate (syll/s)"), ("pause_ratio", "Time spent pausing"),
                ("stuttering_like_per_100_syllables", "Stuttering-like disfluencies / 100 syll"),
                ("hnr_db", "Harmonics-to-noise ratio (dB)"), ("jitter_local_pct", "Jitter (%)"),
                ("shimmer_local_pct", "Shimmer (%)")]
INDICATOR_NAMES = {
    "stuttering_like_disfluencies": "Stuttering-like disfluencies",
    "voice_quality_strain": "Voice quality strain",
    "slowed_speech": "Slowed speech",
    "rapid_cluttered_speech": "Rapid, cluttered speech",
    "reduced_prosody": "Reduced prosody (flat intonation)",
    "word_finding_difficulty": "Word-finding difficulty",
    "reduced_loudness": "Reduced loudness",
    "significant_change_from_baseline": "Significant change from baseline",
}
DISCLAIMER = ("This report summarises automated measurements of conversational speech captured by a voice "
              "assistant. It is not a diagnosis and not a medical device. Recording conditions, language, mood "
              "and context affect every measure. Interpret it alongside an assessment by a qualified professional.")

CSS = """
:root{--ink:#1d2430;--muted:#5b6472;--line:#d9dee6;--soft:#f4f6f9;--accent:#2f5d8a;--warn:#a5521a;--ok:#2e6b45}
*{box-sizing:border-box}
html{background:#fff}
body{margin:0;background:#fff;color:var(--ink);font:14px/1.5 -apple-system,"Segoe UI",Roboto,"Helvetica Neue",
 Arial,"Noto Sans","Noto Sans CJK SC","Hiragino Sans","Malgun Gothic",sans-serif}
main{max-width:980px;margin:0 auto;padding:32px 24px 48px}
h1{font-size:26px;margin:0 0 4px;letter-spacing:-.01em}
h2{font-size:18px;margin:32px 0 10px;padding-bottom:6px;border-bottom:2px solid var(--ink)}
h3{font-size:14px;margin:18px 0 6px;color:var(--accent);text-transform:uppercase;letter-spacing:.04em}
p{margin:6px 0}
.sub{color:var(--muted)}
.meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:18px 0}
.meta div{background:var(--soft);border-radius:6px;padding:10px 12px}
.meta b{display:block;font-size:18px}
.meta span{color:var(--muted);font-size:12px}
.notice{border-left:4px solid var(--warn);background:#fbf3ec;padding:10px 14px;border-radius:4px;margin:14px 0}
ul.findings{padding-left:20px;margin:6px 0}
ul.findings li{margin:4px 0}
table{width:100%;border-collapse:collapse;margin:6px 0 12px;font-size:13px}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;color:var(--muted);font-weight:600;background:var(--soft)}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
td.ref{color:var(--muted);font-size:12px;max-width:230px}
.flag{color:var(--warn);font-weight:600}
.tag{display:inline-block;padding:1px 7px;border-radius:10px;font-size:12px;background:var(--soft)}
.tag.watch{background:#fbf3ec;color:var(--warn)}.tag.persistent{background:#f6e3e3;color:#8a2626}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}
.chart{border:1px solid var(--line);border-radius:6px;padding:8px 10px}
.chart h4{margin:0 0 4px;font-size:13px}
.bar{height:8px;background:var(--soft);border-radius:4px;overflow:hidden;min-width:120px}
.bar i{display:block;height:100%;background:var(--accent)}
.small{font-size:12px;color:var(--muted)}
ol.refs{font-size:12px;color:var(--muted);padding-left:20px}
footer{margin-top:36px;padding-top:10px;border-top:1px solid var(--line);font-size:12px;color:var(--muted)}
svg text{font:10px sans-serif;fill:var(--muted)}
@media (max-width:640px){main{padding:20px 16px}td.ref{display:none}}
@media print{main{max-width:none;padding:0}h2{break-after:avoid}section,table,.chart{break-inside:avoid}
 @page{size:A4;margin:16mm 14mm}a{color:inherit;text-decoration:none}}
"""


# --------------------------------------------------------------------------- helpers
def _fmt(v: Any, d: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return f"{v:,.{d}f}" if isinstance(v, (int, float)) else e(str(v))


def _date(ts: str | None) -> str:
    return e(ts[:10]) if ts else "–"


def _direction(vals: list[float], metric: str) -> str:
    if len(vals) < 3:
        return "–"
    slope = float(np.polyfit(np.arange(len(vals)), vals, 1)[0])
    sd = R.STD_FLOOR.get(metric, 0.0) or (float(np.std(vals)) or 1.0)
    return "rising" if slope > 0.25 * sd else "falling" if slope < -0.25 * sd else "stable"


def _spark(vals: list[float], mean: float | None, std: float | None, w: int = 110, h: int = 26) -> str:
    if len(vals) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    if mean is not None and std:
        lo, hi = min(lo, mean - std), max(hi, mean + std)
    span = (hi - lo) or 1.0
    y = lambda v: h - 3 - (v - lo) / span * (h - 6)  # noqa: E731
    x = lambda i: 2 + i * (w - 4) / (len(vals) - 1)  # noqa: E731
    band = ""
    if mean is not None and std:
        band = (f'<rect x="0" y="{y(mean + std):.1f}" width="{w}" height="{max(1, y(mean - std) - y(mean + std)):.1f}" '
                f'fill="#e7edf5"/>')
    pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vals))
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="trend">{band}'
            f'<polyline points="{pts}" fill="none" stroke="#2f5d8a" stroke-width="1.5"/>'
            f'<circle cx="{x(len(vals) - 1):.1f}" cy="{y(vals[-1]):.1f}" r="2.5" fill="#2f5d8a"/></svg>')


def _chart(title: str, pts: list[dict[str, Any]], mean: float | None, std: float | None) -> str:
    vals = [p["value"] for p in pts if p.get("value") is not None]
    if len(vals) < 2:
        return ""
    w, h, l, r, t, b = 300, 130, 40, 8, 8, 22
    lo, hi = min(vals), max(vals)
    if mean is not None and std:
        lo, hi = min(lo, mean - std), max(hi, mean + std)
    pad = (hi - lo) * 0.08 or abs(hi) * 0.05 or 1.0
    lo, hi = lo - pad, hi + pad
    X = lambda i: l + i * (w - l - r) / (len(vals) - 1)  # noqa: E731
    Y = lambda v: t + (hi - v) / (hi - lo) * (h - t - b)  # noqa: E731
    parts = [f'<line x1="{l}" y1="{h - b}" x2="{w - r}" y2="{h - b}" stroke="#d9dee6"/>']
    if mean is not None and std:
        parts.append(f'<rect x="{l}" y="{Y(mean + std):.1f}" width="{w - l - r}" '
                     f'height="{max(1, Y(mean - std) - Y(mean + std)):.1f}" fill="#e7edf5"/>')
    if mean is not None:
        parts.append(f'<line x1="{l}" y1="{Y(mean):.1f}" x2="{w - r}" y2="{Y(mean):.1f}" stroke="#8aa4c0" '
                     f'stroke-dasharray="4 3"/>')
    for v in (hi - pad, lo + pad):
        parts.append(f'<text x="{l - 4}" y="{Y(v) + 3:.1f}" text-anchor="end">{_fmt(v, 2 if abs(v) < 10 else 0)}</text>')
    d0, d1 = _date(pts[0].get("date")), _date(pts[-1].get("date"))
    if d0 == d1:
        d0, d1 = "session 1", f"session {len(vals)}"
    parts.append(f'<text x="{l}" y="{h - 6}">{d0}</text>')
    parts.append(f'<text x="{w - r}" y="{h - 6}" text-anchor="end">{d1}</text>')
    path = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
    parts.append(f'<polyline points="{path}" fill="none" stroke="#2f5d8a" stroke-width="2"/>')
    parts += [f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="2.6" fill="#2f5d8a"/>' for i, v in enumerate(vals)]
    return (f'<div class="chart"><h4>{e(title)}</h4><svg width="100%" viewBox="0 0 {w} {h}" role="img" '
            f'aria-label="{e(title)} across {len(vals)} sessions">{"".join(parts)}</svg></div>')


def _latest(p: dict[str, Any]) -> tuple[dict[str, float], str, dict[str, float] | None]:
    """Latest values, where they come from, and (for a closed session) its deviations from the baseline as it
    was *before* that session, which Paralingo records when the session ends."""
    for s in reversed(p["sessions"]):
        sm = s.get("summary") or {}
        if sm.get("metrics_mean"):
            return (sm["metrics_mean"], f"last completed session ({_date(s.get('ended_at') or s.get('started_at'))})",
                    sm.get("deviations_from_baseline") or {})
    utts = [u for s in p["sessions"] for u in s.get("utterances", [])][-20:]
    return (R.mean_metrics([R.utterance_metrics(u) for u in utts]) if utts else {}), "most recent turns", None


# --------------------------------------------------------------------------- report
def render_report(p: dict[str, Any], summary: dict[str, Any], *, generator_version: str,
                  agent_id: str | None = None, last_sessions: int = 20) -> str:
    a = p["assessments"]
    sp = p["speaker"]
    who = sp.get("display_name") or sp["speaker_id"]
    sessions = p["sessions"][-last_sessions:]
    utts = [u for s in sessions for u in s.get("utterances", [])]
    lang = R.dominant_language(utts) or (a.get("language_use") or {}).get("primary")
    pack = get_pack(lang) if lang else get_pack("en")
    base = p["baseline"]
    bm = base["metrics"]
    latest, latest_src, pre_dev = _latest(p)
    health = bool(p["consent"].get("health_indicators"))
    starts = [s.get("started_at") for s in p["sessions"] if s.get("started_at")]
    speech_s = sum((s.get("summary") or {}).get("total_speech_s") or 0 for s in p["sessions"])
    if not speech_s:
        speech_s = base.get("speech_seconds_used") or 0
    q = Counter((u.get("acoustics") or {}).get("audio_quality", {}).get("quality") or "unknown" for u in utts
                if u.get("acoustics"))
    channels = Counter(s.get("channel") or "unspecified" for s in sessions)
    artic_ref = (f"typical ~{pack.articulation_norm_sps:g} {'morae' if pack.syllable_unit == 'mora' else 'syll'}/s "
                 f"for {pack.name} [4]") if lang else "compare with baseline"

    # ---- measures table
    rows_html: list[str] = []
    deviations: list[tuple[str, float]] = []
    trends_noted: list[tuple[str, str]] = []
    for group, metrics in GROUPS:
        body = []
        for m, label, unit, d, ref in metrics:
            v = latest.get(m)
            b = bm.get(m) or {}
            pts = (p["trends"].get(m) or [])[-last_sessions:]
            vals = [x["value"] for x in pts if x.get("value") is not None]
            if v is None and not b.get("n") and not vals:
                continue
            if pre_dev is not None:          # vs the baseline before the latest session
                z, src = (pre_dev.get(m), "personal") if m in pre_dev else (None, "none")
            else:
                z, src = R.zscore(m, v, base, lang) if v is not None else (None, "none")
            flag = ""
            if z is not None and src == "personal" and abs(z) >= 2:
                flag = f' <span class="flag" title="vs this person\'s baseline">({z:+.1f} SD)</span>'
                deviations.append((label, z))
            direction = _direction(vals, m)
            if direction in ("rising", "falling") and len(vals) >= 4:
                trends_noted.append((label, direction))
            base_txt = (f"{_fmt(b.get('mean'), d)} ± {_fmt(b.get('std'), d)} <span class='small'>(n={b['n']})</span>"
                        if b.get("n") else "–")
            body.append(
                f"<tr><td>{e(label)}{' <span class=small>(' + e(unit) + ')</span>' if unit else ''}</td>"
                f"<td class='num'>{_fmt(v, d)}{flag}</td><td class='num'>{base_txt}</td>"
                f"<td>{_spark(vals, b.get('mean'), b.get('std'))}</td><td>{e(direction)}</td>"
                f"<td class='ref'>{e(ref.format(artic=artic_ref))}</td></tr>")
        if body:
            rows_html.append(f"<tr><th colspan='6' style='background:#fff;color:var(--accent)'>{e(group)}</th></tr>"
                             + "".join(body))

    # ---- key findings (plain language, cautious)
    findings: list[str] = []
    n_sess = len(p["sessions"])
    findings.append(f"Based on {n_sess} session{'s' if n_sess != 1 else ''} and about "
                    f"{speech_s / 60:.1f} minutes of speech"
                    + (f" between {_date(min(starts))} and {_date(max(starts))}." if starts else "."))
    findings.append({"established": "The personal baseline is established, so changes are judged against this "
                                    "person's own usual speech.",
                     "provisional": "The personal baseline is provisional (still few samples); comparisons are "
                                    "less reliable.",
                     "insufficient_data": "There is not yet enough speech for a personal baseline; values are "
                                          "shown without comparison."}[base["status"]])
    for label, z in sorted(deviations, key=lambda t: -abs(t[1]))[:5]:
        findings.append(f"{label} in the {latest_src} was {'higher' if z > 0 else 'lower'} than this person's "
                        f"usual ({z:+.1f} SD).")
    for label, d in trends_noted[:4]:
        findings.append(f"{label} has been {d} across recent sessions.")
    if health:
        active = [i for i in a["speech_indicators"] if i.get("status") != "resolved"]
        if active:
            findings.append("Screening signals to review: " + ", ".join(
                f"{INDICATOR_NAMES.get(i['indicator'], i['indicator'])} ({i['status']})" for i in active) + ".")
        else:
            findings.append("No speech screening signals are currently active.")
    poor = q.get("poor", 0)
    if utts and poor >= max(1, len(utts) * 0.3):
        findings.append(f"Recording quality was poor in {poor} of {len(utts)} turns; acoustic measures from these "
                        "turns were excluded or are less reliable.")
    lu = a.get("language_use") or {}
    if lu.get("shares"):
        names = ", ".join(f"{get_pack(k).name} {round(100 * v)}%" for k, v in lu["shares"].items())
        findings.append(f"Languages: {names}" + (f"; switches language in {round(100 * lu['mixed_turn_ratio'])}% "
                                                  "of turns" if lu.get("mixed_turn_ratio") else "") + ".")
    if not deviations and not trends_noted:
        findings.insert(2, "No notable changes from this person's usual speech were detected.")

    # ---- trend charts
    charts = "".join(_chart(t, (p["trends"].get(m) or [])[-last_sessions:], (bm.get(m) or {}).get("mean"),
                            (bm.get(m) or {}).get("std")) for m, t in TREND_CHARTS)

    # ---- indicators
    if health:
        inds = a["speech_indicators"]
        if inds:
            ind_html = "<table><tr><th>Signal</th><th>Status</th><th>Seen</th><th>Evidence</th>" \
                       "<th>Other possible explanations</th></tr>" + "".join(
                f"<tr><td><b>{e(INDICATOR_NAMES.get(i['indicator'], i['indicator']))}</b><br>"
                f"<span class='small'>{e(i.get('description') or '')}</span></td>"
                f"<td><span class='tag {e(i['status'])}'>{e(i['status'])}</span></td>"
                f"<td class='small'>{i.get('occurrences', 0)}x<br>{_date(i.get('first_seen'))} to "
                f"{_date(i.get('last_seen'))}</td>"
                f"<td class='small'>{'<br>'.join(e(x) for x in i.get('evidence', []))}</td>"
                f"<td class='small'>{'<br>'.join(e(x) for x in i.get('confounders', []))}</td></tr>"
                for i in inds) + "</table>"
        else:
            ind_html = "<p>No screening signals have been raised.</p>"
        ind_html += ("<p class='small'>A signal is 'watch' when seen in a session and 'persistent' when seen in 3 of "
                     "the last 5 evaluated sessions. Signals are screening prompts for a professional's attention, "
                     "not findings.</p>")
    else:
        ind_html = ("<p>Not evaluated: the person has not consented to speech screening (health indicators). "
                    "The measures above are still shown.</p>")

    # ---- style and skills
    st = a["speaking_style"]
    style_html = "".join(f"<tr><td>{e(k.replace('_', ' ').capitalize())}</td><td>{_fmt(v, 1)}</td></tr>"
                         for k, v in st.items() if v not in (None, "unknown"))
    sc = (a["communication_skills"].get("scores") or {})
    skills_html = "".join(
        f"<tr><td>{e(k.capitalize())}</td><td class='num'>{v:.0f}</td>"
        f"<td><div class='bar'><i style='width:{max(0, min(100, v)):.0f}%'></i></div></td></tr>"
        for k, v in sc.items() if v is not None and k != "overall")

    # ---- sessions
    sess_rows = []
    for s in reversed(sessions):
        sm = s.get("summary") or {}
        uq = Counter((u.get("acoustics") or {}).get("audio_quality", {}).get("quality") for u in s.get("utterances", []))
        sess_rows.append(
            f"<tr><td>{_date(s.get('started_at'))}</td><td>{e(s.get('channel') or '–')}</td>"
            f"<td>{e(s.get('context') or '–')}</td><td class='num'>{sm.get('utterance_count', len(s.get('utterances', [])))}</td>"
            f"<td class='num'>{_fmt(sm.get('total_speech_s'), 0)}</td>"
            f"<td>{e(((sm.get('languages') or {}).get('primary')) or '–')}</td>"
            f"<td>{e(sm.get('dominant_emotion') or '–')}</td>"
            f"<td class='small'>{uq.get('poor', 0)} poor / {sum(uq.values())}</td>"
            f"<td class='small'>{e(', '.join(sm.get('indicators_triggered') or []) if health else '')}</td></tr>")

    obs = sorted(p["observations"], key=lambda o: o["timestamp"])[-10:]
    if not health:
        obs = [o for o in obs if o["category"] != "health_indicator"]
    obs_html = "".join(f"<tr><td>{_date(o['timestamp'])}</td><td>{e(o['agent_id'])}</td><td>{e(o['category'])}</td>"
                       f"<td>{e(o['observation'])}</td><td class='num'>{_fmt(o.get('confidence'), 2)}</td></tr>"
                       for o in reversed(obs))

    acc = p["accent"].get("current_estimate") or {}
    period = f"{_date(min(starts))} to {_date(max(starts))}" if starts else "no sessions yet"
    quality_txt = ", ".join(f"{k} {v}" for k, v in q.most_common()) or "no audio analysed"
    chan_txt = ", ".join(f"{e(k)} ({v})" for k, v in channels.most_common()) or "–"
    from .store import utcnow
    generated = utcnow()

    out = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Speech Report: {e(who)}</title>
<meta name="generator" content="Paralingo {e(generator_version)}">
<style>{CSS}</style></head>
<body><main>
<header>
<p class="sub">Speech Report · generated {_date(generated)} by Paralingo {e(generator_version)}</p>
<h1>{e(who)}</h1>
<p class="sub">Speaker ID {e(sp['speaker_id'])} · {period}</p>
<div class="meta">
<div><b>{n_sess}</b><span>sessions</span></div>
<div><b>{len(utts)}</b><span>turns analysed in detail</span></div>
<div><b>{speech_s / 60:.1f} min</b><span>speech</span></div>
<div><b>{e(base['status'].replace('_', ' '))}</b><span>personal baseline</span></div>
<div><b>{e(get_pack(lang).name if lang else '–')}</b><span>main language</span></div>
</div>
<div class="notice"><b>Not a diagnosis.</b> {e(DISCLAIMER)}</div>
</header>

<section><h2>Summary</h2><ul class="findings">{''.join(f'<li>{e(f)}</li>' for f in findings)}</ul></section>

<section><h2>Measures</h2>
<p class="small">Latest: {e(latest_src)}. Baseline: mean ± standard deviation over all analysed turns. Values
marked <span class="flag">(±SD)</span> differ by 2 standard deviations or more from this person's baseline as it
was before that session.
Reference values are commonly cited norms; most come from sustained vowels or read speech, not conversation,
so the person's own baseline is the better comparison.</p>
<table><tr><th>Measure</th><th>Latest</th><th>Baseline</th><th>Recent sessions</th><th>Trend</th>
<th>Reference</th></tr>{''.join(rows_html) or '<tr><td colspan=6>No measurements yet.</td></tr>'}</table>
</section>

{f'<section><h2>Trends across sessions</h2><p class="small">Line: session averages. Dashed line and band: personal baseline (mean ± 1 SD).</p><div class="charts">{charts}</div></section>' if charts else ''}

<section><h2>Speech screening signals</h2>{ind_html}</section>

<section><h2>Communication and speaking style</h2>
<div class="charts"><div><h3>Style</h3><table>{style_html or '<tr><td>Not enough data yet.</td></tr>'}</table></div>
<div><h3>Communication scores (0-100)</h3><table>{skills_html or '<tr><td>Not enough data yet.</td></tr>'}</table>
<p class="small">Heuristic scores for adapting a voice agent's behaviour; not clinical ratings.</p></div></div>
{f"<p>Accent (estimate recorded by an agent): {e(str(acc.get('label')))} (confidence {_fmt(acc.get('confidence'), 2)}).</p>" if acc.get('label') else ''}
</section>

{f'<section><h2>Notes from voice agents</h2><table><tr><th>Date</th><th>Agent</th><th>Category</th><th>Observation</th><th>Confidence</th></tr>{obs_html}</table></section>' if obs_html else ''}

<section><h2>Sessions</h2>
<table><tr><th>Date</th><th>Channel</th><th>Context</th><th>Turns</th><th>Speech (s)</th><th>Language</th>
<th>Main emotion (est.)</th><th>Audio</th><th>{'Signals' if health else ''}</th></tr>
{''.join(sess_rows) or '<tr><td colspan=9>No sessions yet.</td></tr>'}</table>
</section>

<section><h2>Methods and data quality</h2>
<p>Speech was captured during conversations with a voice agent ({chan_txt}). Paralingo measured each user turn
from the audio and, where available, the speech-recognition transcript. Audio quality of analysed turns:
{e(quality_txt)}. Turns with poor audio are excluded from voice measures.</p>
<ul class="findings">
<li><b>Pitch</b>: autocorrelation pitch tracking; median pitch agrees with Praat at r = 0.99 [5].</li>
<li><b>Jitter, shimmer, HNR</b>: cycle-to-cycle measures on connected conversational speech. These run higher
(jitter, shimmer) and lower (HNR) than the sustained-vowel norms in [2]; on average they are about 1.05x
(jitter) and 0.98x (shimmer) Praat's values on the same recordings [5].</li>
<li><b>Rates</b>: syllables (morae for Japanese) per second of speech; compared with typical speakers of the
same language [4].</li>
<li><b>Fluency</b>: counted from the transcript. Speech recognition often removes fillers and repetitions, so
these can be undercounted.</li>
<li><b>Emotion and communication scores</b>: estimates from voice and words, for adapting the agent; not
clinical measures.</li>
<li><b>Consent</b>: voice analysis {'yes' if p['consent'].get('voice_analysis') else 'no'}; speech screening
{'yes' if health else 'no'}; transcripts stored {'yes' if p['consent'].get('store_transcripts', True) else 'no'};
granted {_date(p['consent'].get('granted_at'))}{(' via ' + e(p['consent']['granted_via'])) if p['consent'].get('granted_via') else ''}.</li>
</ul>
<h3>References</h3>
<ol class="refs">{''.join(f'<li>{e(t)}</li>' for t in REFERENCES.values())}</ol>
</section>

<footer>Paralingo {e(generator_version)} · profile {e(p['profile_id'])} revision {p['revision']} ·
exported by {e(agent_id or 'unknown agent')} on {e(generated)} · Paralingo is open source
(Apache-2.0), created by Namash Aggarwal: https://github.com/namashworks/paralingo</footer>
</main></body></html>
"""
    return out
