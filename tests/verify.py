"""Read the report of the film at the end of tests/verify.vel."""
import json
import sys

out = open(sys.argv[1] + "/out.txt").read().splitlines()
r = json.loads([l for l in out if l.startswith("json ")][0][5:])
assert r["frames"] == 6 and r["clean"] is False
f = r["findings"]
# The box comes at frame 3: it pops in, and three frames show it over the edge.
assert f["motion"] == 1 and f["pad"] == 3 and f["clip"] == 3 and f["contrast"] == 0 and f["total"] == 7, f
first = r["first_defect"]
assert first["frame"] == 3 and first["rule"] == "clip_violation" and first["bbox"] == {"x": -40, "y": 200, "w": 80, "h": 40}, first
assert [d["rule"] for d in r["defects"]] == ["clip_violation"] * 3 + ["pop-in", "outside"], r["defects"]
pairs = r["audit"]["word_collision_details"]
assert r["audit"]["word_collisions"] == 1 and pairs[0]["text_a"] == "behind" and pairs[0]["text_b"] == "greenhouse"
assert pairs[0]["first_frame"] == 0 and pairs[0]["span_frames"] == 6, pairs
print("the report reads back")
