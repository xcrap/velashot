"""Read the JSON reports and measure the first jump of the hiss again."""
import json
import math
import sys
from pathlib import Path

lines = (Path(sys.argv[1]) / "out.txt").read_text().splitlines()
reports = [json.loads(l) for l in lines if l.startswith("{")]
assert [r["passed"] for r in reports] == [True, False, False, False]
assert [r["finite"] for r in reports] == [True, True, True, False]
assert len(reports[0]["checks"]) == 11 and all(reports[0]["checks"].values())
assert [k for k, v in reports[1]["checks"].items() if not v] == ["clicks"], reports[1]["checks"]
assert reports[3]["rms_dbfs"] is None

M = 2 ** 64 - 1
state, x = 0x9E3779B97F4A7C15, []
for i in range(48000):
    state ^= state << 13 & M
    state ^= state >> 7
    state ^= state << 17 & M
    level = -72.7712 if i < 24000 else -42.7712
    x.append(((state >> 11 & 0x1FFFFF) / 1048576 - 1) * 10 ** (level / 20) * 1.7320508)


def db(v):
    return 20 * math.log10(v)


a = (1 / (2 * math.pi * 4000)) / (1 / (2 * math.pi * 4000) + 1 / 48000)
y, before, high = 0, 0, []
for v in x:
    y = a * (y + v - before)
    before = v
    high.append(y * y)
part = [sum(high[i:i + 240]) / 240 for i in range(0, 48000, 240)]
floor = [db(math.sqrt(min(part[i:i + 20]))) for i in range(0, 200, 20)]
want = [500, sum(floor[2:5]) / 3, sum(floor[5:8]) / 3, db(math.sqrt(sum(v * v for v in x[:960]) / 960)), db(max(map(abs, x[-960:])))]
got = list(map(float, next(l for l in lines if l.startswith("jump")).split()[1:]))
worst = max(abs(p - q) for p, q in zip(got, want))
assert worst < 1e-9, (got, want)
print("largest difference", worst, "dB")
