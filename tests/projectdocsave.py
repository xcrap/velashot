"""Reads what projectdocsave wrote with Python's own JSON module."""
import hashlib, json, os, sys
stage = sys.argv[1]
def load(name):
    raw = open(os.path.join(stage, "save", name), "rb").read()
    assert raw.endswith(b"}\n"), name
    doc = json.loads(raw)
    assert raw.decode() == json.dumps(doc, indent=2, ensure_ascii=False) + "\n", name
    return doc
one = load("deep/new/one.json")
assert one["later"] == {"x": [1.1, 2000.0, "é"]}, one
started = load("started.json")
assert [c["at"] for c in started["clips"]] == [0, 90, 102]
for v in started["media"].values():
    path = v if isinstance(v, str) else v["path"]
    assert os.path.exists(os.path.join(stage, "save", path)), path
assert load("bare.json")["clips"] == []
print("projectdocsave files agree with Python")
