"""The plans tests/projectopsplace.vel made for the sample projects, beside the samples."""
import json, os, sys

stage = sys.argv[1]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for name, shift, first in [("groups", 17, 3), ("masks", 0, 9), ("paths", 40, 3)]:
    child = json.load(open(os.path.join(root, "tests", "projects", name + ".json"), encoding="utf-8"))
    plan = json.load(open(os.path.join(stage, "place-" + name + ".json"), encoding="utf-8"))
    ops = plan["ops"]
    by = lambda op: [o for o in ops if o["op"] == op]
    assert ops[0] == {"op": "guard", "revision": plan["revision"]}
    lanes = sorted({c["track"] for c in child["clips"]})
    assert plan["track"] == first and plan["tracks"] == len(lanes)
    assert len(by("add")) == len(child["clips"])
    for op, clip in zip(by("add"), child["clips"]):
        want = dict(clip, id="p.c." + clip["id"], src="p.m." + clip["src"], at=clip["at"] + shift,
                    track=first + lanes.index(clip["track"]),
                    parent="p.g." + clip["parent"] if clip.get("parent") else "p.root")
        if "matte" in clip:
            want["matte"] = dict(clip["matte"], clip="p.c." + clip["matte"]["clip"])
        assert op["clip"] == want, (name, op["clip"], want)
    used = {c["src"] for c in child["clips"]}
    used |= {child["media"][u]["text_path"] for u in used if "text_path" in child["media"][u]}
    sources = {o["id"]: o["source"] for o in by("generate")}
    assert set(sources) == {"p.m." + u for u in used}
    for u in used:
        got, want = dict(sources["p.m." + u]), dict(child["media"][u])
        if want["type"] == "text" and want.get("font", "").endswith((".ttf", ".otf")):
            assert got.pop("font") == "/fonts/" + u + ".ttf"
            want.pop("font")
        if "text_path" in want:
            want["text_path"] = "p.m." + want["text_path"]
        assert got == want, (name, got, want)
    assert len(by("group")) == plan["groups"]
print("3 placed projects agree with Python")
