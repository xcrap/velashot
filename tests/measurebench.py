"""Checks the reports of tests/measurebench.vel with separate calculations."""
import json
import math
import pathlib
import struct
import sys

here = pathlib.Path(sys.argv[1]) / "bench"
MASK = (1 << 64) - 1


def load(name):
    return json.loads((here / name).read_text())


def near(a, b, slack, what):
    assert abs(a - b) <= slack, f"{what}: {a} is not {b}"


def seed_of(seed, scene, stream):
    x = seed ^ (scene * 0x9E3779B97F4A7C15 & MASK) ^ (stream * 0xBF58476D1CE4E5B9 & MASK)
    z = (x ^ x >> 30) * 0xBF58476D1CE4E5B9 & MASK
    w = (z ^ z >> 27) * 0x94D049BB133111EB & MASK
    return w ^ w >> 31


def plain_exr(path):
    """The pixels of an uncompressed FLOAT file with the channels A, B, G and R."""
    data = path.read_bytes()
    assert data[:8] == struct.pack("<II", 20000630, 2), path
    at, header = 8, {}
    while data[at]:
        end = data.index(0, at)
        kind = data.index(0, end + 1)
        size = struct.unpack_from("<I", data, kind + 1)[0]
        header[data[at:end].decode()] = data[kind + 5:kind + 5 + size]
        at = kind + 5 + size
    assert header["compression"] == b"\0"
    _, _, x1, y1 = struct.unpack("<4i", header["dataWindow"])
    w, h = x1 + 1, y1 + 1
    rows = struct.unpack_from(f"<{h}Q", data, at + 1)
    pixels = []
    for y, place in enumerate(rows):
        line, size = struct.unpack_from("<iI", data, place)
        assert line == y and size == w * 16
        lanes = struct.unpack_from(f"<{w * 4}f", data, place + 8)
        for x in range(w):
            pixels.append((lanes[w * 3 + x], lanes[w * 2 + x], lanes[w + x]))
    return w, h, pixels


def median(values):
    values = sorted(values)
    n = len(values)
    return values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2


# The random numbers of each scene and use.
seeds = [int(x) for x in (here / "seeds.txt").read_text().split()]
want = [seed_of(7, a, b) for a in range(3) for b in range(3)] + [seed_of(MASK, 9, 0x5741524D0003)]
assert seeds == want, "seeds differ"

# Runs: all fields, and the noise of the references from their files.
first, second = load("first.json"), load("second.json")
assert list(first) == ["schema", "backend", "width", "height", "frames", "seed", "budget_ms", "ref_spp", "scenes"]
assert first["ref_spp"] == 4 and second["ref_spp"] is None and first["budget_ms"] is None
assert first == load("new/before.json") and second == load("after.json")
for doc, spp in (first, 2), (second, 4):
    assert (doc["schema"], doc["width"], doc["height"], doc["frames"], doc["seed"]) == (1, 16, 12, 3, 7)
    assert [r["scene"] for r in doc["scenes"]] == ["matte_room", "mirror_motion", "fog_mist"]
    for r in doc["scenes"]:
        assert r["spp"] == spp and r["nonfinite_pixels"] == 0 and r["ms_per_frame"] > 0
        for key in "rmse_raw", "rmse_corrected", "luma_rmse_corrected", "ref_noise_rmse", "shimmer_mean":
            assert r[key] >= 0 and math.isfinite(r[key]), (r["scene"], key)
        assert math.isfinite(r["bias_pct"]) and r["shimmer_mean"] > 0
        w, h, a = plain_exr(here / "refs" / f"{r['scene']}_16x12_a.exr")
        _, _, b = plain_exr(here / "refs" / f"{r['scene']}_16x12_b.exr")
        assert (w, h) == (16, 12)
        gap = [(p - q) ** 2 for x, y in zip(a, b) for p, q in zip(x, y)]
        # The mean of two halves keeps a quarter of the squares of their difference.
        near(r["ref_noise_rmse"], math.sqrt(sum(gap) / len(gap) / 4), 1e-9, r["scene"] + " reference noise")
        near(r["rmse_corrected"], math.sqrt(max(0.0, r["rmse_raw"] ** 2 - r["ref_noise_rmse"] ** 2)), 1e-9, r["scene"] + " corrected")

# 64 times the samples leave about an eighth of the noise.
coarse, fine = load("coarse.json"), load("fine.json")
for a, b in zip(coarse["scenes"], fine["scenes"]):
    ratio = b["rmse_corrected"] / a["rmse_corrected"]
    assert ratio < 0.3, f"{a['scene']}: noise falls only to {ratio:.3f}"
    assert abs(b["bias_pct"]) < 2.0, f"{b['scene']}: bias {b['bias_pct']}"

budget = load("budget.json")
assert budget["budget_ms"] == 5 and 1 <= budget["scenes"][0]["spp"] <= 1024
assert budget["scenes"][0]["shimmer_mean"] is None

# Comparisons.
old, new = load("b.json"), load("a.json")
told = load("verdicts.json")
assert [s["verdict"] for s in told["scenes"]] == ["pareto_better", "faster_noisier", "slower_cleaner", "pareto_worse", "unchanged"]
late = {s["scene"]: s for s in new["scenes"]}
for key in "ms_per_frame", "rmse_corrected", "shimmer_mean", "bias_pct":
    change = [100 * (late[s["scene"]][key] - s[key]) / abs(s[key]) for s in old["scenes"]]
    near(told["median_pct_change"][key], median(change), 1e-4, "median of " + key)
    for s, pct in zip(told["scenes"], change):
        near(s[key]["pct_change"], pct, 1e-4, s["scene"] + " " + key)
page = (here / "verdicts.md").read_text()
assert page.startswith("trace_benchmark compare: cpu -> cpu (5 scenes)\n\n| scene | spp |")
assert "| matte_room | 8->8 | 10.00 -> 8.00 (-20.0%) | 0.2000 -> 0.1600 (-20.0%) |" in page, page
assert page.count("\n") == 10

real = load("compare.json")
assert len(real["scenes"]) == 3 and real["scenes"][0]["before_spp"] == 2 and real["scenes"][0]["after_spp"] == 4
print("the reports agree")
