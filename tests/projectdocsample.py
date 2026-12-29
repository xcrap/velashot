"""The layers inside the child project of tests/projects/comp-motion.json, placed again with
Python: the pose of the layer in the child, then the pose of the child in the project."""
import json, math, os, sys

stage = sys.argv[1]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load = lambda name: json.load(open(os.path.join(root, "tests", "projects", name), encoding="utf-8"))
outer, inner = load("comp-motion.json"), load("comp-motion-inner.json")

def value(v, t, other):
    if v is None: return other
    if not isinstance(v, list): return v
    if t <= v[0]["at"]: return v[0]["value"]
    for a, b in zip(v, v[1:]):
        if t < b["at"]:
            u = (t - a["at"]) / (b["at"] - a["at"])
            if a.get("ease") == "smooth": u = u * u * (3 - 2 * u)
            return a["value"] + (b["value"] - a["value"]) * u
    return v[-1]["value"]

def move(p, transform, rect, t):
    g = lambda k, other: value(transform.get(k), t, other)
    ax, ay = rect[0] + rect[2] / 2, rect[1] + rect[3] / 2
    x, y = (p[0] - ax) * g("scale_x", 1), (p[1] - ay) * g("scale_y", 1)
    r = math.radians(g("rotation", 0))
    return (ax + g("tx", 0) + x * math.cos(r) - y * math.sin(r), ay + g("ty", 0) + x * math.sin(r) + y * math.cos(r))

replies = json.load(open(os.path.join(stage, "sample-nested.json"), encoding="utf-8"))
assert len(replies) == len(inner["clips"])
layers = {c["id"]: c for c in inner["clips"]}
scale = lambda t: outer["groups"]["lens"]["transform"]["scale_x"][0]["value"] + 0.3 * min(t, 24) / 24
checked = 0
for reply in replies:
    layer = layers[reply["inside"]]
    rect = layer["rect"]
    assert reply["columns"] == ["frame", "comp_frame", "x", "y", "status", "margin_px"]
    assert len(reply["rows"]) == 24 and reply["uncovered"] == []
    for frame, sub, x, y, status, margin in reply["rows"]:
        assert frame == sub
        p = move((rect[0] + rect[2] * 0.25, rect[1] + rect[3] * 0.75), layer.get("transform", {}), rect, sub)
        inside = 0 <= p[0] <= 480 and 0 <= p[1] <= 270
        p = move(p, {"scale_x": scale(frame), "scale_y": scale(frame)}, [0, 0, 480, 270], frame)
        assert abs(p[0] - x) < 0.003 and abs(p[1] - y) < 0.003, (layer["id"], frame, p, x, y)
        assert status == ("ok" if inside else "cropped"), (layer["id"], frame, status)
        assert abs(margin - (scale(frame) - 1) * 135) < 0.003, (frame, margin)
        checked += 1
print(checked, "nested places agree with Python")
