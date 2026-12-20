# Speech Passport and Speech Report

Paralingo can export what it has learned about a speaker in two forms:

| | **Speech Passport** | **Speech Report** |
|---|---|---|
| For | Voice agents and AI systems | Speech-language pathologists, doctors, researchers, the person themselves |
| File | `caller-42.passport.json` | `caller-42.speech-report.html` |
| Contents | Personal baseline, turn-taking timing, languages, speaking style, skills, agent guidance, a ready-made prompt paragraph | Summary in plain language, measures with baselines and reference values, trend charts, screening signals, methods and references |
| Transcripts or audio | Never | Never |
| Opens with | Any JSON reader; import with Paralingo in one call | Any browser, offline; prints to PDF |

Both are made from the speaker's working profile (`caller-42.speech.json`), which stays where it is.

## In Python

```python
from paralingo import SpeechProfileEngine

support = SpeechProfileEngine("profiles", agent_id="support-bot")
sid = support.start_session("caller-42", channel="phone")
for text in ["Um, hi, I was charged twice.", "I think the amount is wrong, you know?",
             "Okay, thank you, that helps a lot."]:
    support.analyze_utterance("caller-42", session_id=sid, transcript=text, t_start=0, t_end=2.4)
support.end_session("caller-42", sid)

passport = support.export_passport("caller-42", "caller-42.passport.json")   # for another agent
support.export_report("caller-42", "caller-42.speech-report.html")           # for a clinician

# A different voice agent, possibly another company, with its own storage:
sales = SpeechProfileEngine("other-profiles", agent_id="sales-bot")
print(sales.import_passport("caller-42.passport.json")["imported"])
print(sales.get_summary("caller-42")["prompt_context"])                      # personalised from turn one
```

## The Speech Passport

A small JSON document ([schema](../paralingo/schema/passport.schema.json)) built for machines:

| Section | What an agent does with it |
|---|---|
| `guidance` | Language to reply in, how long to wait before replying (`end_of_turn_silence_ms`), TTS rate, prioritised adaptations |
| `prompt_context` | Paste into the LLM's system prompt |
| `baseline` | The person's usual values (mean, SD, n per metric), so change is detected from the first turn |
| `language_use`, `speaking_style`, `communication_skills`, `emotional_trend`, `accent` | Background for personalisation |
| `speech_indicators` | Non-diagnostic screening signals, **only if the person consented** to health indicators |
| `source`, `generator`, `consent_at_export` | Where it came from, how much speech it is based on, and the consent held at export |
| `integrity` | SHA-256 checksum, and an optional signature |

### Importing

`import_passport` checks the passport first, then **fills gaps only**: it never overwrites a baseline
metric, guidance or assessment the receiving profile already has. Real-time turn-taking is personalised
straight away, because `TurnDetector.from_profile` reads the imported pause timing.

**Consent is never imported.** The passport records the consent the source held, but each service must
obtain the person's consent itself (`set_consent`). Screening signals are imported only if the receiving
profile has `health_indicators` consent.

### Integrity and signatures

Every passport carries `integrity.digest`: the SHA-256 of the document without its `integrity` block,
canonicalised with the [JSON Canonicalization Scheme (RFC 8785)](https://www.rfc-editor.org/rfc/rfc8785).
Any change to the file makes the check fail.

To prove *who* made it, sign it with a key both parties share:

```python
# sketch
doc = support.export_passport("caller-42", sign_key=SHARED_SECRET)     # adds an HMAC-SHA256 signature
sales.import_passport(doc, key=SHARED_SECRET)                          # rejects forged or unsigned passports
```

From the command line or the HTTP API, set the environment variable `PARALINGO_PASSPORT_KEY`.

Verifying in JavaScript (or any language with an RFC 8785 library):

```javascript
// sketch: Node.js
import { createHash } from "node:crypto";
const canon = (v) => v === null || typeof v !== "object" ? JSON.stringify(v)
  : Array.isArray(v) ? "[" + v.map(canon).join(",") + "]"
  : "{" + Object.keys(v).sort().map((k) => JSON.stringify(k) + ":" + canon(v[k])).join(",") + "}";
const { integrity, ...body } = passport;
const ok = createHash("sha256").update(canon(body), "utf8").digest("hex") === integrity.digest;
```

## The Speech Report

One HTML file with no scripts and no external resources. It works offline, can be attached to a medical
record or an email, and prints cleanly to A4 or PDF (browser → Print → Save as PDF). Sections:

1. **Header**: who, period, sessions, minutes of speech, baseline status, main language, and a
   "not a diagnosis" notice.
2. **Summary**: plain-language findings: changes from the person's own baseline, trends across sessions,
   screening signals, recording quality, languages.
3. **Measures**: voice (pitch, jitter, shimmer, HNR, loudness), prosody, rate and pauses, fluency
   (stuttering-like disfluencies per 100 syllables, fillers), language and affect. Each shows the latest
   value, the personal baseline (mean ± SD), a sparkline of recent sessions, the trend, and a commonly cited
   reference with its source. Changes of 2 SD or more from the person's baseline before that session are
   flagged.
4. **Trends across sessions**: charts with the personal baseline band.
5. **Speech screening signals**: only with consent, each with evidence and other possible explanations.
6. **Communication and speaking style**, **notes from voice agents**, and a **session log**.
7. **Methods and data quality**: how each measure was made, accuracy against Praat, recording conditions,
   consent, and numbered references.

All text from the profile is escaped, so a name or note can't inject content into the page.

### For clinicians reading a report

* The measures come from **conversational speech** captured by a voice assistant, often over the phone,
  not from a sustained vowel recorded in a clinic. Jitter and shimmer are higher, and HNR lower, than
  the sustained-vowel norms; the **person's own baseline and trend** are the more meaningful comparison.
* Fluency counts depend on the speech recogniser keeping fillers and repetitions.
* Emotion and communication scores are estimates for adapting an agent's behaviour, not clinical ratings.
* The report is a screening aid. It is not a diagnosis, and Paralingo is not a medical device.

## Command line

```bash
python -m paralingo --root profiles passport caller-42 -o caller-42.passport.json
python -m paralingo --root other-profiles import-passport caller-42.passport.json
python -m paralingo --root profiles report caller-42 -o caller-42.speech-report.html
```

## HTTP API

| Request | Scope | Returns |
|---|---|---|
| `GET /v1/speakers/{id}/passport?download=true` | `profiles:read` | The passport (as a file download with `download=true`) |
| `POST /v1/speakers/{id}/passport` | `profiles:write` | Imports the passport in the body; `422` if it fails its checks |
| `GET /v1/speakers/{id}/report?download=true&sessions=20` | `profiles:read` | The HTML report |

## Privacy

* Neither file contains transcripts or audio. Borrowed terms (words the speaker uses from another
  language) appear only if the person allowed transcripts to be stored.
* Screening signals appear only with the person's `health_indicators` consent.
* Every export and import is recorded in the profile's audit log.
* Both files describe a person's speech and may be health-related: share them only with the person's
  agreement and over secure channels. The person may ask for their own copy at any time (data
  portability).
