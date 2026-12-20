# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Namash Aggarwal (https://github.com/namashworks/paralingo)
"""Speech Passport: a portable, machine-readable summary of how a person speaks.

The working profile (``<speaker>.speech.json``) holds raw turns, transcripts and an audit log. The passport is
what you hand to *another* voice agent so it understands the person from the first second: their personal
baseline, turn-taking timing, languages, speaking style, communication skills and the agent guidance - with
no transcripts or audio.

* :func:`build_passport` / ``SpeechProfileEngine.export_passport`` - create one.
* :func:`verify_passport` - check its SHA-256 digest and, optionally, an HMAC signature.
* ``SpeechProfileEngine.import_passport`` - seed a profile from one (consent is never imported: the receiving
  service must obtain its own).

Format: ``paralingo/schema/passport.schema.json``.
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from .store import ProfileError, _json_default, utcnow

PROJECT_URL = "https://github.com/namashworks/paralingo"

FORMAT = "paralingo-passport"
FORMAT_VERSION = "1.0"
SCHEMA_PATH = Path(__file__).parent / "schema" / "passport.schema.json"
SCHEMA_URL = "https://raw.githubusercontent.com/namashworks/paralingo/main/paralingo/schema/passport.schema.json"

try:  # optional
    import jsonschema  # type: ignore

    _VALIDATOR = jsonschema.Draft202012Validator(json.loads(SCHEMA_PATH.read_text("utf-8")))
except Exception:  # pragma: no cover - jsonschema missing
    _VALIDATOR = None


class PassportError(ProfileError):
    """The passport is malformed, tampered with or not signed as required."""


# --------------------------------------------------------------------------- integrity
def _jcs_number(x: float | int) -> str:
    """A number as ECMAScript writes it (RFC 8785 section 3.2.2.3), so JavaScript and other JCS
    implementations produce the same bytes as Python."""
    if isinstance(x, bool):
        raise TypeError("bool is not a number")
    if isinstance(x, int):
        return str(x)
    if x != x or x in (float("inf"), float("-inf")):
        raise ValueError("NaN and infinity are not allowed in JSON")
    if x == 0:
        return "0"
    sign, digits, exp = Decimal(repr(x)).as_tuple()     # repr = shortest round-trip digits, like ECMAScript
    ds = "".join(map(str, digits)).rstrip("0") or "0"
    exp += len("".join(map(str, digits))) - len(ds)
    k, n = len(ds), exp + len(ds)                         # value = 0.ds x 10^n
    if k <= n <= 21:
        s = ds + "0" * (n - k)
    elif 0 < n <= 21:
        s = ds[:n] + "." + ds[n:]
    elif -6 < n <= 0:
        s = "0." + "0" * (-n) + ds
    else:
        e_ = n - 1
        s = ds[0] + ("." + ds[1:] if k > 1 else "") + "e" + ("+" if e_ > 0 else "-") + str(abs(e_))
    return ("-" if sign else "") + s


def _jcs(v: Any) -> str:
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, (int, float)):
        return _jcs_number(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, dict):
        items = sorted(((str(k), val) for k, val in v.items()), key=lambda kv: kv[0].encode("utf-16-be"))
        return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + _jcs(val) for k, val in items) + "}"
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(_jcs(x) for x in v) + "]"
    return _jcs(_json_default(v))


def canonical_bytes(doc: dict[str, Any]) -> bytes:
    """The bytes that are hashed and signed: the document without its ``integrity`` block, canonicalised
    with the JSON Canonicalization Scheme (RFC 8785), UTF-8. Any JCS library reproduces them, e.g. in
    JavaScript ``sha256(canonicalize(passportWithoutIntegrity))``."""
    return _jcs({k: v for k, v in doc.items() if k != "integrity"}).encode("utf-8")


def _sign(data: bytes, key: str | bytes) -> str:
    k = key.encode("utf-8") if isinstance(key, str) else key
    return hmac.new(k, data, hashlib.sha256).hexdigest()


def seal(doc: dict[str, Any], sign_key: str | bytes | None = None) -> dict[str, Any]:
    """Add the integrity block (SHA-256 digest, and an HMAC-SHA256 signature if a key is given)."""
    data = canonical_bytes(doc)
    integ: dict[str, Any] = {"algorithm": "sha256", "digest": hashlib.sha256(data).hexdigest(),
                             "canonicalization": "RFC8785"}
    if sign_key:
        integ["signature"] = {"algorithm": "hmac-sha256", "value": _sign(data, sign_key)}
    doc["integrity"] = integ
    return doc


def validate_passport(doc: dict[str, Any]) -> list[str]:
    """Schema errors (empty if valid, or if jsonschema isn't installed)."""
    if _VALIDATOR is None:
        return []
    return [f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}"
            for e in _VALIDATOR.iter_errors(json.loads(json.dumps(doc, default=_json_default)))]


def verify_passport(doc: dict[str, Any], key: str | bytes | None = None, *,
                    require_signature: bool = False) -> dict[str, Any]:
    """Check format, schema, digest and (if ``key`` is given) signature. Raises :class:`PassportError`;
    returns ``{"digest_ok": True, "signed": bool, "signature_ok": bool | None}``."""
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise PassportError("not a Paralingo passport")
    if str(doc.get("format_version", "")).split(".")[0] != FORMAT_VERSION.split(".")[0]:
        raise PassportError(f"unsupported passport version {doc.get('format_version')}")
    errs = validate_passport(doc)
    if errs:
        raise PassportError("passport does not match its schema: " + "; ".join(errs[:5]))
    integ = doc.get("integrity") or {}
    data = canonical_bytes(doc)
    if integ.get("algorithm") != "sha256" or not hmac.compare_digest(
            str(integ.get("digest", "")), hashlib.sha256(data).hexdigest()):
        raise PassportError("integrity check failed: the passport was changed after it was created")
    sig = integ.get("signature")
    signature_ok = None
    if key is not None:
        if not sig:
            raise PassportError("passport is not signed")
        signature_ok = sig.get("algorithm") == "hmac-sha256" and hmac.compare_digest(
            str(sig.get("value", "")), _sign(data, key))
        if not signature_ok:
            raise PassportError("signature does not match: wrong key, or the passport was forged")
    elif require_signature:
        raise PassportError("a signature is required but no key was given to check it")
    return {"digest_ok": True, "signed": bool(sig), "signature_ok": signature_ok}


# --------------------------------------------------------------------------- build
def _period(p: dict[str, Any]) -> tuple[str | None, str | None]:
    starts = [s.get("started_at") for s in p["sessions"] if s.get("started_at")]
    ends = [s.get("ended_at") or s.get("started_at") for s in p["sessions"]]
    ends = [e for e in ends if e]
    return (min(starts) if starts else None, max(ends) if ends else None)


def build_passport(profile: dict[str, Any], summary: dict[str, Any], *, agent_id: str | None,
                   generator_version: str, include_indicators: bool | None = None,
                   sign_key: str | bytes | None = None) -> dict[str, Any]:
    """Create a sealed passport from a profile and its ``get_summary`` output."""
    p = profile
    a = p["assessments"]
    first, last = _period(p)
    health_ok = bool(p["consent"].get("health_indicators"))
    if include_indicators and not health_ok:
        raise ProfileError("speech indicators can only be exported with the speaker's health_indicators consent")
    with_ind = health_ok if include_indicators is None else bool(include_indicators)
    base = p["baseline"]
    rt = [s["realtime"] for s in p["sessions"] if isinstance(s.get("realtime"), dict)]
    eot = (rt[-1].get("end_of_turn_delay_ms") if rt else None)
    doc: dict[str, Any] = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "schema": SCHEMA_URL,
        "generated_at": utcnow(),
        "generator": {"name": "paralingo", "version": generator_version, "url": PROJECT_URL, "agent_id": agent_id},
        "source": {
            "profile_id": p["profile_id"],
            "profile_revision": p["revision"],
            "sessions": len(p["sessions"]),
            "utterances": sum(len(s.get("utterances", [])) for s in p["sessions"]),
            "speech_seconds": base.get("speech_seconds_used", 0.0),
            "first_session_at": first,
            "last_session_at": last,
        },
        "speaker": {k: copy.deepcopy(p["speaker"].get(k)) for k in ("speaker_id", "display_name", "languages")},
        "consent_at_export": {k: p["consent"].get(k) for k in
                              ("voice_analysis", "health_indicators", "store_transcripts", "granted_at", "granted_via")},
        "guidance": {k: copy.deepcopy(p["agent_guidance"].get(k)) for k in
                     ("language", "end_of_turn_silence_ms", "recommended_tts_rate_pct",
                      "recommended_speaking_rate_wpm", "adaptations")},
        "turn_taking": {"end_of_turn_silence_ms": p["agent_guidance"].get("end_of_turn_silence_ms"),
                        "last_measured_end_of_turn_delay_ms": eot},
        "language_use": copy.deepcopy(a.get("language_use")),
        "speaking_style": copy.deepcopy(a["speaking_style"]),
        "communication_skills": {k: copy.deepcopy(a["communication_skills"].get(k))
                                 for k in ("scores", "strengths", "areas_to_improve")},
        "emotional_trend": {"trend": a["emotional_state"].get("trend"),
                            "recent_labels": list(a["emotional_state"].get("recent_labels", []))[-10:]},
        "accent": {"estimate": copy.deepcopy(p["accent"].get("current_estimate")),
                   "markers": [m.get("marker") for m in p["accent"].get("phonetic_markers", [])][:20],
                   "intelligibility": p["accent"].get("intelligibility")},
        "baseline": {
            "status": base["status"],
            "sessions_used": base["sessions_used"],
            "utterances_used": base["utterances_used"],
            "metrics": {m: {k: s.get(k) for k in ("n", "mean", "std", "min", "max")}
                        for m, s in sorted(base["metrics"].items()) if s.get("n")},
        },
        "speech_indicators": ([{k: i.get(k) for k in ("indicator", "status", "occurrences", "first_seen", "last_seen",
                                                      "evidence", "confounders", "disclaimer")}
                               for i in a["speech_indicators"] if i.get("status") != "resolved"]
                              if with_ind else None),
        "prompt_context": summary.get("prompt_context"),
    }
    if doc["language_use"]:
        doc["language_use"].pop("updated_at", None)
    if doc["guidance"].get("adaptations") is None:
        doc["guidance"]["adaptations"] = []
    return seal(doc, sign_key)


# --------------------------------------------------------------------------- import
def apply_passport(p: dict[str, Any], doc: dict[str, Any], *, imported_at: str) -> dict[str, Any]:
    """Fill gaps in profile ``p`` from a verified passport; never overwrites what the profile already knows.
    Returns what was imported and what was skipped."""
    done: list[str] = []
    skipped: list[str] = []
    sp = doc.get("speaker") or {}
    if sp.get("display_name") and not p["speaker"].get("display_name"):
        p["speaker"]["display_name"] = sp["display_name"]
        done.append("display_name")
    langs = p["speaker"].setdefault("languages", [])
    new = [x for x in sp.get("languages") or [] if x not in langs]
    if new:
        langs.extend(new)
        done.append("languages")

    # personal baseline: only metrics this profile doesn't have yet (never double-count)
    base = p["baseline"]
    got = []
    for m, s in (doc.get("baseline") or {}).get("metrics", {}).items():
        cur = base["metrics"].get(m)
        if cur and cur.get("n"):
            continue
        n, std = int(s.get("n") or 0), float(s.get("std") or 0.0)
        if n < 1 or s.get("mean") is None:
            continue
        base["metrics"][m] = {"n": n, "mean": s["mean"], "std": std, "m2": round(std * std * max(0, n - 1), 6),
                              "min": s.get("min"), "max": s.get("max")}
        got.append(m)
    if got:
        if not base.get("sessions_used"):
            base["sessions_used"] = int(doc["baseline"].get("sessions_used") or 0)
            base["utterances_used"] = int(doc["baseline"].get("utterances_used") or 0)
            base["speech_seconds_used"] = float((doc.get("source") or {}).get("speech_seconds") or 0.0)
            base["status"] = doc["baseline"].get("status", base["status"])
        done.append(f"baseline ({len(got)} metrics)")

    a = p["assessments"]
    fresh = not p["sessions"]
    if doc.get("speaking_style") and (fresh or a["speaking_style"].get("pace") == "unknown"):
        a["speaking_style"] = copy.deepcopy(doc["speaking_style"])
        done.append("speaking_style")
    cs = doc.get("communication_skills") or {}
    if cs.get("scores") and not a["communication_skills"].get("scores"):
        a["communication_skills"].update(copy.deepcopy(cs))
        a["communication_skills"]["updated_at"] = imported_at
        done.append("communication_skills")
    if doc.get("language_use") and not a.get("language_use"):
        a["language_use"] = {**copy.deepcopy(doc["language_use"]), "updated_at": imported_at}
        done.append("language_use")
    acc = doc.get("accent") or {}
    if acc.get("estimate") and not p["accent"].get("current_estimate"):
        p["accent"]["current_estimate"] = copy.deepcopy(acc["estimate"])
        done.append("accent")
    if acc.get("intelligibility") is not None and p["accent"].get("intelligibility") is None:
        p["accent"]["intelligibility"] = acc["intelligibility"]

    g = doc.get("guidance") or {}
    if fresh or not p["agent_guidance"].get("updated_at"):
        p["agent_guidance"] = {**{k: copy.deepcopy(v) for k, v in g.items()}, "updated_at": imported_at}
        done.append("agent_guidance")
    else:
        skipped.append("agent_guidance (this profile already has its own)")

    inds = doc.get("speech_indicators") or []
    if inds:
        if p["consent"].get("health_indicators"):
            have = {i["indicator"] for i in a["speech_indicators"]}
            added = [dict(i, sessions_flagged=[]) for i in inds if i["indicator"] not in have]
            a["speech_indicators"].extend(added)
            if added:
                done.append(f"speech_indicators ({len(added)})")
        else:
            skipped.append("speech_indicators (needs this speaker's health_indicators consent here)")

    rec = {"imported_at": imported_at, "generated_at": doc.get("generated_at"),
           "generator": doc.get("generator"), "source_profile_id": (doc.get("source") or {}).get("profile_id"),
           "digest": (doc.get("integrity") or {}).get("digest"), "imported": done, "skipped": skipped}
    p["extensions"].setdefault("paralingo.passport_imports", []).append(rec)
    p["extensions"]["paralingo.passport_imports"] = p["extensions"]["paralingo.passport_imports"][-20:]
    return {"imported": done, "skipped": skipped}
