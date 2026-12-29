"""Reads the reports of tests/solvejson.vel with Python's json and checks their shape."""

import json
import math
import sys
from pathlib import Path

FRAMES = 79
stage = Path(sys.argv[1])
fixed = ["fps", "size", "source_start_s", "frames", "identity_review", "applied_swaps"]
body = ["joints", "projected_px", "confidence", "visible_count", "detector_residual_px"]
flat = ["px_per_m", "origin_px"]
want = {
    "grounded": flat + body + ["support", "target", "physics"],
    "rapid": flat + body + ["rapid", "hands", "steady", "support"],
    "patches": flat + body + ["flight", "refine", "pronation", "hands", "shoulder_moment_nm_per_kg", "steady", "support"],
    "actor": flat + body + ["actor", "shoulder_moment_nm_per_kg", "steady"],
    "prior": flat + body + ["depth_provider"],
    "background": flat + body + ["hands", "steady", "reference_to_image", "support"],
    "camera": body + ["shoulder_moment_nm_per_kg", "observed", "steady", "support", "camera"],
    "lens": body + ["flight", "actor", "support", "camera"],
}


def shape(x):
    out = []
    while isinstance(x, list):
        out.append(len(x))
        assert all(isinstance(y, list) == isinstance(x[0], list) for y in x)
        assert not isinstance(x[0], list) or len({len(y) for y in x}) == 1
        x = x[0]
    return out


def finite(x):
    if isinstance(x, dict):
        return all(finite(y) for y in x.values())
    if isinstance(x, list):
        return all(finite(y) for y in x)
    return not isinstance(x, float) or math.isfinite(x)


for name, keys in want.items():
    r = json.loads((stage / f"{name}.json").read_text())
    assert list(r) == fixed + keys, (name, list(r))
    assert finite(r), name
    assert r["frames"] == FRAMES and r["size"] == [900, 720] and len(r["joints"]) == 18
    assert shape(r["projected_px"]) == [FRAMES, 18, 2] and shape(r["confidence"]) == [FRAMES, 18]
    assert list(r["identity_review"]["wrists"]) == ["low_left", "low_right", "overlap", "review_swaps"]
    s = r.get("support")
    if s:
        assert shape(s["scores"]) == shape(s["sole_clearance_m"]) == shape(s["sole_pitch_deg"]) == [FRAMES, 2]
        held = {f for side in s["intervals"].values() for a, b in side for f in range(a, b)}
        assert len(held) == s["supported_frames"], name
        assert s["mode"] == ("calibrated" if "camera" in r else "support_relative")
        assert ("patches" in s) == (name in ("patches", "lens"))
    if "hands" in r:
        assert shape(r["hands"]["rotvec"]) == [FRAMES, 30, 3] and shape(r["hands"]["visible"]) == [FRAMES, 2]
        assert r["hands"]["joints"][0] == "LeftHandThumb1" and all(all(v) for v in r["hands"]["visible"])
    if "actor" in r:
        a = r["actor"]
        assert shape(a["source_joints_m"]) == [FRAMES, 18, 3] and len(a["bones"]) == len(a["length_ratios"]) == 14
    if "flight" in r:
        assert r["flight"]["supported_frames"] + r["flight"]["air_frames"] == FRAMES
        assert r["flight"]["improved"] == bool(r["flight"]["corrected_frames"])
    if "pronation" in r:
        assert all(len(r["pronation"]["sides"][side]["twist_deg"]) == FRAMES for side in ("left", "right"))
    if "reference_to_image" in r:
        assert shape(r["reference_to_image"]) == [FRAMES, 3, 3]
    if "observed" in r:
        assert shape(r["observed"]["offsets_m"]) == [21, 3]
assert json.loads((stage / "grounded.json").read_text())["source_start_s"] == 1.25
assert json.loads((stage / "prior.json").read_text())["source_start_s"] is None
print("reports hold")
