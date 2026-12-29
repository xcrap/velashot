"""Works the levels out again from the samples, with whole numbers and fractions."""
import array, json, math, os, sys, wave
from fractions import Fraction as F
stage = sys.argv[1]
said = {}
for line in open(os.path.join(stage, "out.txt")):
    name, rest = line.split(" ", 1)
    said[name] = json.loads(rest)
w = wave.open(os.path.join(stage, "beat.wav"))
hz, pcm = w.getframerate(), array.array("h", w.readframes(w.getnframes()))


def levels(rate, start, end, attack, release, sensitivity):
    warm = max(0, start - math.ceil(F(40 * max(attack, release)) * rate / 1000))
    up, down = (0.0 if t == 0 else math.exp(-1000 / (t * float(rate))) for t in (attack, release))
    state, out = 0.0, []
    for f in range(warm, end):
        part = pcm[2 * math.ceil(F(f * hz) / rate):2 * math.ceil(F((f + 1) * hz) / rate)]
        power = sum(s * s for s in part) / (len(part) * 2**30) if part else 0.0
        state = power + (up if power > state else down) * (state - power)
        if f >= start:
            out.append(min(1.0, sensitivity * math.sqrt(state)))
    return out


def check(name, rate, start, end, how, quiet, loud, tolerance, at=0):
    r = said[name]
    keys = r["keys"]
    assert (r["start"], r["end"]) == (start, end), r
    want = [quiet + (loud - quiet) * x for x in levels(rate, start, end, *how)]
    worst = 0
    for i, v in enumerate(want):
        a = max((k for k in keys if k["at"] <= at + i), key=lambda k: k["at"])
        b = min((k for k in keys if k["at"] >= at + i), key=lambda k: k["at"], default=a)
        x = a["value"] if a is b else a["value"] + (at + i - a["at"]) / (b["at"] - a["at"]) * (b["value"] - a["value"])
        worst = max(worst, abs(x - v) / abs(loud - quiet))
    assert abs(worst - r["max_error"]) < 1e-9, (name, worst, r["max_error"])
    assert r["capped"] == (r["max_error"] > tolerance)
    return keys


usual = check("usual", F(60), 0, 121, (12, 80, 3), 0, 1, 0.02)
assert list(said["usual"]) == ["ok", "input", "rate", "start", "end", "keys", "max_error", "capped"]
assert not said["usual"]["capped"] and 4 < len(usual) < 60, len(usual)
exact = check("exact", F(30), 0, 60, (12, 80, 3), 100, -20, 0)
assert len(exact) == 60 and all(isinstance(k["value"], float) for k in exact)
part = check("part", F(30000, 1001), 20, 50, (0, 200, 2), 0, 1, 0.02, -5)
assert part[0]["at"] == -5 and part[-1]["at"] == 24 and part[0]["audio_range"] == {"quiet": 0, "loud": 1} and "audio_range" not in part[1]
few = check("few", F(60), 0, 121, (12, 80, 3), 0, 1, 0.02)
assert len(few) == 3 and said["few"]["capped"]
assert said["quiet"]["keys"] == [{"at": 0, "value": 0, "audio_range": {"quiet": 0, "loud": 1}}], said["quiet"]
assert said["loud"]["keys"] == [{"at": 0, "value": 1}] and isinstance(said["loud"]["keys"][0]["value"], int), said["loud"]
for k in usual:
    assert k["value"] in (0, 1) or k["value"] == float(f"{k['value']:.8g}"), k
print("keys follow the sound")
