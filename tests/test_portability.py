# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Namash Aggarwal (https://github.com/namashworks/paralingo)
"""Speech Passport (agent-readable) and Speech Report (human-readable)."""
import copy
import json

import numpy as np
import pytest

from paralingo import SpeechProfileEngine
from paralingo.__main__ import main as cli
from paralingo.passport import PassportError, validate_passport, verify_passport
from paralingo.realtime import TurnDetector

SR = 16000
SECRET_TEXT = "my card number ends in 4242"


def _voice(f0, dur, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * SR)) / SR
    x = 0.3 * sum((0.6 / k) * np.sin(2 * np.pi * k * f0 * (1 + 0.003 * rng.normal()) * t) for k in range(1, 6))
    pad = lambda d: rng.normal(0, 5e-4, int(d * SR))  # noqa: E731
    return np.concatenate([pad(.3), x, pad(.6), x[: len(x) // 2], pad(.3)])


def _speaker(root, sid="caller-1", sessions=3, health=False):
    eng = SpeechProfileEngine(root, agent_id="bank-bot")
    eng.update_speaker(sid, display_name="Asha", languages=["en-AU"])
    if health:
        eng.set_consent(sid, health_indicators=True)
    texts = ["Um, hi, I was charged twice for the same order.", "I think the the amount is wrong, you know?",
             SECRET_TEXT, "Okay, thank you, that is really helpful."]
    for s in range(sessions):
        ses = eng.start_session(sid, channel="phone")
        for i, t in enumerate(texts):
            eng.analyze_utterance(sid, session_id=ses, samples=_voice(160 + s, 1.2, s * 10 + i), sample_rate=SR,
                                  transcript=t, response_latency_s=0.7)
        eng.end_session(sid, ses)
    return eng


# ----------------------------------------------------------------------- passport
def test_passport_export_is_valid_portable_and_private(tmp_path):
    eng = _speaker(tmp_path / "a")
    doc = eng.export_passport("caller-1", tmp_path / "p.json")
    assert doc["format"] == "paralingo-passport" and validate_passport(doc) == []
    assert verify_passport(doc) == {"digest_ok": True, "signed": False, "signature_ok": None}
    on_disk = json.loads((tmp_path / "p.json").read_text("utf-8"))
    assert on_disk == doc
    assert SECRET_TEXT not in json.dumps(doc)                  # no transcripts
    assert doc["speech_indicators"] is None                    # no health consent
    assert doc["baseline"]["metrics"]["f0_mean_hz"]["n"] >= 5
    assert doc["guidance"]["end_of_turn_silence_ms"] and doc["prompt_context"]
    assert doc["generator"]["agent_id"] == "bank-bot"
    with pytest.raises(Exception, match="health_indicators consent"):
        eng.export_passport("caller-1", include_indicators=True)
    actions = [x["action"] for x in eng.get_profile("caller-1")["audit_log"]]
    assert "export_passport" in actions


def test_passport_detects_tampering_and_checks_signatures(tmp_path):
    eng = _speaker(tmp_path / "a", sessions=1)
    doc = eng.export_passport("caller-1", sign_key="shared-secret")
    assert verify_passport(doc, "shared-secret")["signature_ok"] is True
    with pytest.raises(PassportError, match="signature"):
        verify_passport(doc, "wrong-secret")
    bad = copy.deepcopy(doc)
    bad["guidance"]["end_of_turn_silence_ms"] = 99
    with pytest.raises(PassportError, match="integrity"):
        verify_passport(bad)
    unsigned = eng.export_passport("caller-1")
    with pytest.raises(PassportError, match="not signed"):
        verify_passport(unsigned, "shared-secret")
    with pytest.raises(PassportError, match="required"):
        verify_passport(unsigned, require_signature=True)
    with pytest.raises(PassportError, match="not a Paralingo passport"):
        verify_passport({"format": "something-else"})


def test_passport_import_personalises_a_new_agent(tmp_path):
    src = _speaker(tmp_path / "a")
    doc = src.export_passport("caller-1")
    dst = SpeechProfileEngine(tmp_path / "b", agent_id="airline-bot")
    res = dst.import_passport(doc)
    assert res["speaker_id"] == "caller-1" and res["digest_ok"]
    p = dst.get_profile("caller-1")
    assert p["baseline"]["metrics"]["f0_mean_hz"]["mean"] == doc["baseline"]["metrics"]["f0_mean_hz"]["mean"]
    assert p["baseline"]["status"] == doc["baseline"]["status"]
    assert p["agent_guidance"]["end_of_turn_silence_ms"] == doc["guidance"]["end_of_turn_silence_ms"]
    assert p["speaker"]["display_name"] == "Asha" and "en-AU" in p["speaker"]["languages"]
    assert p["consent"]["health_indicators"] is False                   # consent is never imported
    assert p["extensions"]["paralingo.passport_imports"][0]["digest"] == doc["integrity"]["digest"]
    assert p["sessions"] == [] and SECRET_TEXT not in json.dumps(p)
    det = TurnDetector.from_profile(dst, "caller-1", sample_rate=16000)  # turn-taking personalised at once
    assert abs(det.pause_s - (doc["guidance"]["end_of_turn_silence_ms"] - 250) / 1000) < 1e-6
    # the new agent's next turn is judged against the imported baseline
    ses = dst.start_session("caller-1")
    r = dst.analyze_utterance("caller-1", session_id=ses, samples=_voice(230, 1.2, 99), sample_rate=SR)
    assert r["baseline_deviations"].get("f0_mean_hz", 0) > 2


def test_passport_import_fills_gaps_only(tmp_path):
    src = _speaker(tmp_path / "a")
    doc = src.export_passport("caller-1")
    dst = _speaker(tmp_path / "b", sessions=1)
    before = copy.deepcopy(dst.get_profile("caller-1")["baseline"]["metrics"]["f0_mean_hz"])
    res = dst.import_passport(doc)
    assert dst.get_profile("caller-1")["baseline"]["metrics"]["f0_mean_hz"] == before
    assert any("agent_guidance" in s for s in res["skipped"])


def test_indicators_travel_only_with_consent_on_both_sides(tmp_path):
    src = _speaker(tmp_path / "a", health=True)
    with src.store.edit("caller-1", agent_id="t", action="test") as p:     # pretend a signal was raised
        p["assessments"]["speech_indicators"] = [{
            "indicator": "reduced_prosody", "status": "watch", "occurrences": 1, "evidence": ["flat"],
            "confounders": ["reading aloud"], "disclaimer": "non-diagnostic", "first_seen": None, "last_seen": None}]
    doc = src.export_passport("caller-1")
    assert doc["speech_indicators"][0]["indicator"] == "reduced_prosody"
    dst = SpeechProfileEngine(tmp_path / "b", agent_id="x")
    assert "speech_indicators" in " ".join(dst.import_passport(doc)["skipped"])
    assert dst.get_profile("caller-1")["assessments"]["speech_indicators"] == []
    dst2 = SpeechProfileEngine(tmp_path / "c", agent_id="x")
    dst2.set_consent("caller-1", health_indicators=True)
    dst2.import_passport(doc)
    assert dst2.get_profile("caller-1")["assessments"]["speech_indicators"][0]["indicator"] == "reduced_prosody"


# ----------------------------------------------------------------------- report
def test_report_is_complete_safe_and_private(tmp_path):
    eng = _speaker(tmp_path / "a", health=True)
    eng.update_speaker("caller-1", display_name="<script>alert(1)</script>")
    eng.add_observation("caller-1", category="voice_quality", observation="Hoarse <img src=x onerror=alert(1)>",
                        confidence=0.6)
    html = eng.export_report("caller-1", tmp_path / "r.html")
    assert (tmp_path / "r.html").read_text("utf-8") == html
    for section in ("Not a diagnosis", "Summary", "Measures", "Trends across sessions", "Speech screening signals",
                    "Communication and speaking style", "Sessions", "Methods and data quality", "References"):
        assert section in html, section
    assert "<script>" not in html and "onerror=alert" not in html.replace("onerror=alert(1)&gt;", "")
    assert "&lt;script&gt;" in html and "&lt;img" in html
    assert SECRET_TEXT not in html                              # no transcripts in the report
    assert "Average pitch (F0)" in html and "<svg" in html
    assert "<script" not in html.lower().replace("&lt;script", "")   # no scripts at all


def test_report_without_health_consent_or_sessions(tmp_path):
    eng = _speaker(tmp_path / "a", sessions=1)
    html = eng.export_report("caller-1")
    assert "Not evaluated: the person has not consented" in html
    eng.ensure_profile("new-person")
    html = eng.export_report("new-person")
    assert "No measurements yet" in html and "No sessions yet" in html


# ----------------------------------------------------------------------- CLI
def test_cli_round_trip(tmp_path, monkeypatch, capsys):
    _speaker(tmp_path / "a", sessions=1)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PARALINGO_PASSPORT_KEY", "k1")
    assert cli(["--root", str(tmp_path / "a"), "passport", "caller-1", "-o", "p.json"]) == 0
    assert "signed" in capsys.readouterr().out
    assert cli(["--root", str(tmp_path / "b"), "import-passport", "p.json"]) == 0
    assert json.loads(capsys.readouterr().out)["signature_ok"] is True
    assert cli(["--root", str(tmp_path / "b"), "report", "caller-1", "-o", "r.html"]) == 0
    assert (tmp_path / "r.html").read_text("utf-8").startswith("<!DOCTYPE html>")
