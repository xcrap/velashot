# Marked clips for `performance benchmark`

Four files from Bloodshot, copied unchanged from its `scripts/performance/benchmarks/`. Each one holds the joints that somebody marked by hand in six pictures of a short clip, and where the detector and Bloodshot's rig put the same joints. So the benchmark runs without the clip:

```sh
./velashot performance benchmark tests/performance/dance.json
```

`--observations FILE` and `--fit FILE` add a new detector and a new fit, for the same window of the same clip. The clips are not here. `source`, `start_picture`, `frames` and `fps` in the file tell where each came from.

| File | Counted of marked | Detector, median and 90% in px | Bloodshot's rig |
| --- | --- | --- | --- |
| `dance.json` | 39 of 39 | 21.99, 70.69 | 23.05, 64.40 |
| `rooftop.json` | 22 of 72 | 22.65, 33.37 | 25.71, 40.28 |
| `balance.json` | 34 of 72 | 38.50, 106.86 | 39.54, 111.39 |
| `rope.json` | 35 of 72 | 33.10, 70.92 | 33.25, 70.07 |

The marks are rough and come from coding agents, not from people or from a capture system. A mark counts when two readers agree. `dance.json` had one reader. The numbers are those of Bloodshot's own README, and the test `commandsperformance` checks that Velashot gets the same.

Bloodshot is under the MIT License, © 2026 Anomaly. The full text is in [LICENSE.bloodshot](../../LICENSE.bloodshot).
