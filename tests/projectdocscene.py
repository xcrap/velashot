"""The scenes packages/projectdocscene wrote for the sample projects, read with Python: rows
beside the clips they came from, tables that hold what the rows point at, child scenes as text."""
import json, os, sys

stage = sys.argv[1]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ["image", "exr_seq", "parent", "pin", "file", "at", "duration", "source_in", "speed_num", "speed_den",
        "rect", "crop", "opacity", "blend", "effects", "curves"]

def check(name, scene, doc):
    assert [scene["width"], scene["height"]] == doc["size"], name
    clips = {c["id"]: c for c in doc["clips"]}
    seen = set()
    for row in scene["clips"]:
        mask = row["id"].startswith("#mask:")
        clip = clips[row["id"][6:] if mask else row["id"]]
        assert mask == (row.get("matte_route", 0) < 0), name
        seen.add(clip["id"])
        assert [k for k in row if k in KEYS] == KEYS, (name, list(row))
        assert (row["at"], row["duration"], row["source_in"]) == (clip["at"], clip["duration"], clip.get("in", 0))
        assert len(row["effects"]) == len(clip.get("effects", []))
        assert row["image"] <= len(scene["images"]) and row["parent"] < len(scene["groups"])
        assert row.get("comp", 0) <= len(scene.get("comps", []))
        for curve in row["curves"]:
            authored = clip.get("transform", {}).get(curve["name"])
            if isinstance(authored, list):
                assert [k["value"] for k in curve["keys"]] == [k["value"] for k in authored], name
            elif authored is not None:
                assert [k["value"] for k in curve["keys"]] == [authored], name
    for group, row in zip(scene["groups"], range(99)):
        assert group["parent"] < row and group["id"] in doc["groups"], name
    return seen, clips

files = sorted(f for f in os.listdir(stage) if f.startswith("scene-") and f.endswith(".json"))
assert len(files) == 14
for file in files:
    name = file[6:-5]
    doc = json.load(open(os.path.join(root, "tests", "projects", name + ".json"), encoding="utf-8"))
    raw = open(os.path.join(stage, file), encoding="utf-8").read()
    scene = json.loads(raw)
    assert raw == json.dumps(scene, ensure_ascii=False) + "\n", name
    seen, clips = check(name, scene, doc)
    assert seen == set(clips), (name, set(clips) - seen)
    for text in scene.get("comps", []):
        inner = json.loads(text)
        assert text == json.dumps(inner, ensure_ascii=False, separators=(",", ":")), name
        assert inner["transparent"] is True
        check(name, inner, json.load(open(os.path.join(root, "tests", "projects", "comp-motion-inner.json"), encoding="utf-8")))
print("14 scenes agree with Python")
