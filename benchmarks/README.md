# Paralingo benchmarks

## Turn-taking on real conversations

**Question:** when a person stops speaking, should a voice agent reply now, or keep listening? Reply too
early and it interrupts; too late and it feels slow. This benchmark measures both, on real recorded
conversations, for any end-of-turn detector.

### Method

1. **Data.** The [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/): real meetings, each participant
   on their own headset microphone, with hand-made word transcripts.
2. **Pauses from audio.** AMI's word timings touch end to end (92-95 % of consecutive words have no gap),
   so pauses are recovered from each speaker's own microphone, inside their annotated words, which keeps
   other people's voices out ([segment.py](turntaking/segment.py)).
3. **Decision points.** Every time a speaker stops (silence of 200 ms or more) while nobody else is talking:
   * **hold**: the same speaker went on talking first. Replying here would have interrupted them.
   * **shift**: someone else took the floor. Replying was right, and the other person's real start time
     shows how fast a human was.

   Backchannels ("yeah", "mm-hmm") neither end nor take a turn and are ignored, and so are points
   followed by more than 3 s of silence ([events.py](turntaking/events.py)).
4. **Systems** stream the speaker's own headset audio in 20 ms chunks and, optionally, a live transcript
   (the reference words, 300 ms late, as from streaming speech recognition).
5. **Scores** ([score.py](turntaking/score.py)):
   * **Cut-in rate** at holds (lower is better).
   * **Response delay** at shifts: median, mean and 90th percentile from when the speaker stopped (lower is
     better), the share **responded** within 3 s, and the share **as fast as the human** who actually
     replied.
   * 95 % bootstrap confidence intervals.
6. **Personalisation.** The first 30 % of each meeting is used only to learn each speaker's usual pause
   length (as Paralingo learns it from earlier calls). Every system is scored on the remaining 70 %.

Reference rows: the **humans** in the meeting, and fixed timeouts with **perfect** speech detection (from
the annotations), the best a timeout can possibly do.

### Results: AMI sample (Paralingo 1.3.0)

Four meetings (ES2003a, ES2011a, IS1008a, TS3004a), 5.05 hours of headset audio, **567 holds and 194
shifts** scored. Full table, confidence intervals and settings:
[results/ami-sample.md](results/ami-sample.md) (raw: [ami-sample.json](results/ami-sample.json)).

| System | Cut-ins at holds | Median delay at shifts | As fast as the human |
|---|---|---|---|
| Fixed 500 ms timeout | 52.0 % | 485 ms | 60.7 % |
| Fixed 700 ms timeout | 31.6 % | 695 ms | 48.4 % |
| Fixed 1000 ms timeout | 16.8 % | 985 ms | 36.2 % |
| Paralingo, audio only | 35.6 % | 675 ms | 47.8 % |
| Paralingo + live words | 29.8 % | 725 ms | 44.9 % |
| **Paralingo + live words + final sentences** | **25.6 %** | **595 ms** | **54.4 %** |
| Paralingo + live words, personalised | 16.2 % | 1150 ms | 35.8 % |

Humans in these meetings took the floor a median **550 ms** after the previous speaker stopped.

What this shows:

* **With a live transcript that includes finished sentences, Paralingo cuts in less and replies sooner
  than a 700 ms timeout** (25.6 % vs 31.6 % cut-ins, 595 vs 695 ms). The 95 % intervals (22.0-29.3 % and
  27.9-35.4 %) overlap slightly. The official 16-meeting test set is the next step to tighten them.
* **Audio alone is no better than a timeout.** Pitch and energy cues land on the same trade-off curve as a
  fixed timeout. The gain comes from the words.
* **Personalisation, as implemented in 1.3.0, trades too much speed for safety.** It reaches the lowest
  cut-in rate but is slower than a 1000 ms timeout with a similar rate. Learning each speaker's pause
  length needs a better rule than the 90th percentile used now.
* **Cost:** about 25 ms of CPU per second of audio per stream (real-time factor 0.02-0.03).

Limitations, stated plainly:

* The transcript is simulated from the reference words, so it has no recognition errors. "Final
  sentences" uses AMI's hand punctuation. Real streaming ASR punctuation is noisier, so treat that row as
  an upper bound.
* Four meetings, English only, four-person meetings rather than one-to-one agent calls.
* Pause boundaries come from energy on each headset ([segment.py](turntaking/segment.py)), not from hand
  marking.

### Run it

```bash
# 1. Get the AMI manual annotations (22 MB) and the individual headset audio of the meetings you want
#    from https://groups.inf.ed.ac.uk/ami/download/ into:
#      <data>/annotations/   (ami_public_manual_1.6.2.zip, extracted)
#      <data>/audio/<meeting>/<meeting>.Headset-<n>.wav
# 2. Run: sample (4 dev meetings), dev (18) or test (16, the official AMI test set)
python benchmarks/turntaking/run.py --data <data> --meetings sample --out benchmarks/results
```

### Add your own detector

```python
# sketch
from benchmarks.turntaking.systems import System

class MyDetector:
    name = "my-detector"
    def decisions(self, audio, sr, transcript):        # transcript: [(time_s, text, is_final), ...]
        ...                                           # stream the audio through your model
        return times_when_you_would_reply              # seconds from the start of the stream
```

Pull requests adding detectors (for example open-source end-of-turn models) or datasets are welcome.

### Licence and attribution

The benchmark code is Apache-2.0. The AMI Meeting Corpus is © the AMI Consortium (University of
Edinburgh and partners), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); this
benchmark uses its manual word annotations (v1.6.2) and individual headset audio without modification,
apart from computing pause boundaries as described above. No AMI data is redistributed here. Cite:
Carletta, J. et al. (2005). The AMI Meeting Corpus: A Pre-announcement. *Machine Learning for Multimodal
Interaction*, LNCS 3869, 28-39.
