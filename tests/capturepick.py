"""The reports that tests/capturepick.vel printed: JSON that parses, and a film's --pick."""
import json
import os
import sys

out = open(os.path.join(sys.argv[1], "out.txt")).read()
rows = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
hit, miss = rows
assert hit["pixel"] == {"x": 64, "y": 64} and hit["frame_size"] == {"w": 129, "h": 129} and hit["hit"] is True
assert [l["index"] for l in hit["lights"]][0] == 1 and len(hit["lights"]) == 3
assert abs(sum(l["share_pct"] for l in hit["lights"]) + hit["env"]["share_pct"] + hit["indirect"]["share_pct"] - 100) < 1e-3
for l in hit["lights"]:
    for a, b, c, d in zip(l["rgb"], l["diffuse_rgb"], l["specular_rgb"], l["coat_rgb"]):
        assert abs(a - b - c - d) < 1e-5 * max(1, a)
assert hit["reflection_hit"] == {"hit": True, "light_index": 1, "is_light": True, "is_emissive": True, "distance": 2}
assert [a["dist_m"] for a in hit["aim_highlight"]] == [1, 2]
assert miss == {"pixel": {"x": 2, "y": 2}, "frame_size": {"w": 129, "h": 129}, "hit": False, "lights": []}
print("reports ok")
