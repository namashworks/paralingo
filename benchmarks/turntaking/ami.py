# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Namash Aggarwal (https://github.com/namashworks/paralingo)
"""AMI Meeting Corpus loader (University of Edinburgh, CC BY 4.0, https://groups.inf.ed.ac.uk/ami/).

Expected layout (``--data``)::

    annotations/                 ami_public_manual_1.6.2.zip, extracted (words/, corpusResources/)
    audio/<meeting>/<meeting>.Headset-<n>.wav     individual headset microphones, 16 kHz

The manual word annotations give each word's start and end time. Each participant wears a headset, and
``corpusResources/meetings.xml`` maps participant letters (A-D) to headset channels.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from .events import Word

NITE = "{http://nite.sourceforge.net/}"
# Official AMI "full-corpus ASR" partition (used by most AMI papers).
SPLITS = {
    "dev": "ES2011a ES2011b ES2011c ES2011d IB4001 IB4002 IB4003 IB4004 IB4010 IB4011 IS1008a IS1008b IS1008c "
           "IS1008d TS3004a TS3004b TS3004c TS3004d".split(),
    "test": "EN2002a EN2002b EN2002c EN2002d ES2004a ES2004b ES2004c ES2004d IS1009a IS1009b IS1009c IS1009d "
            "TS3003a TS3003b TS3003c TS3003d".split(),
}
# A small development sample from four recording sites' kick-off meetings.
SAMPLE = ["ES2003a", "ES2011a", "IS1008a", "TS3004a"]


@dataclass
class Channel:
    meeting: str
    speaker: str          # participant letter, A-D
    channel: int          # headset number
    audio: Path


def channels(data: Path, meeting: str) -> list[Channel]:
    tree = ET.parse(data / "annotations" / "corpusResources" / "meetings.xml")
    for m in tree.getroot().iter("meeting"):
        if m.get("observation") == meeting:
            return [Channel(meeting, s.get("nxt_agent"), int(s.get("channel")),
                            data / "audio" / meeting / f"{meeting}.Headset-{s.get('channel')}.wav")
                    for s in m.iter("speaker")]
    raise KeyError(f"meeting {meeting} not in meetings.xml")


def words(data: Path, meeting: str, speaker: str) -> list[Word]:
    """Words with times; punctuation tokens are attached to the preceding word. Vocal sounds (laughter,
    coughs), gaps and disfluency markers are not words and are skipped."""
    path = data / "annotations" / "words" / f"{meeting}.{speaker}.words.xml"
    out: list[Word] = []
    for el in ET.parse(path).getroot():
        if el.tag != "w" or el.get("starttime") is None or el.get("endtime") is None:
            continue
        text = (el.text or "").strip()
        if el.get("punc") == "true":
            if out:
                out[-1].punct += text
            continue
        if text:
            out.append(Word(float(el.get("starttime")), float(el.get("endtime")), text))
    return out


def load_meeting(data: Path, meeting: str) -> tuple[list[Channel], dict[str, list[Word]]]:
    chans = channels(data, meeting)
    return chans, {c.speaker: words(data, meeting, c.speaker) for c in chans}
