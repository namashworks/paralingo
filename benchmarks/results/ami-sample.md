# Turn-taking on real conversations: AMI (ES2003a, ES2011a, IS1008a, TS3004a)

Paralingo 1.3.0. 5.05 hours of headset audio, 567 holds and 194 shifts scored (after the 30 % calibration part of each meeting). Method: [benchmarks/README.md](../README.md).

| System | Cut-ins at holds (95 % CI) | Responded at shifts | Median delay (95 % CI) | 90th pct delay | As fast as the human |
|---|---|---|---|---|---|
| Fixed 500 ms silence timeout | 52.0 % (47.6-56.1) | 86.6 % | 485 ms | 848 ms | 60.7 % |
| Fixed 700 ms silence timeout | 31.6 % (27.9-35.4) | 79.9 % | 695 ms (685-695) | 1365 ms | 48.4 % |
| Fixed 1000 ms silence timeout | 16.8 % (13.8-19.9) | 72.7 % | 985 ms (985-995) | 1785 ms | 36.2 % |
| Paralingo, audio only | 35.6 % (31.7-39.3) | 82.0 % | 675 ms (645-725) | 1217 ms | 47.8 % |
| Paralingo + live words | 29.8 % (26.1-33.7) | 80.4 % | 725 ms (670-740) | 1555 ms | 44.9 % |
| Paralingo + live words, threshold 0.8 | 20.3 % (17.1-23.6) | 73.7 % | 895 ms (865-965) | 1821 ms | 39.2 % |
| Paralingo + live words + final sentences | 25.6 % (22.0-29.3) | 82.5 % | 595 ms (555-655) | 1347 ms | 54.4 % |
| Paralingo + live words, personalised | 16.2 % (13.4-19.2) | 69.1 % | 1150 ms (865-1285) | 2395 ms | 35.8 % |

Fixed timeouts with **perfect** speech detection (from the annotations), the best a timeout can do:

| Timeout | Cut-ins at holds | Delay |
|---|---|---|
| 500 ms | 51.1 % | 500 ms |
| 700 ms | 33.7 % | 700 ms |
| 1000 ms | 21.0 % | 1000 ms |

**Humans** in these meetings took the floor a median **550 ms** after the previous speaker stopped (mean 800 ms, 90th percentile 1965 ms). Pauses within a turn (holds) had a median of 515 ms and a 90th percentile of 1499 ms.

Excluded decision points: backchannel 335, overlap 239, long silence 105, end of recording 4.

Settings: {"min_pause_s": 0.2, "max_gap_s": 3.0, "asr_lag_s": 0.3, "horizon_s": 3.0, "calibration_fraction": 0.3}. Windows AMD64, Python 3.11.9.
