"""Reads a package back with Python alone: names, lengths, hashes and links."""
import hashlib, json, os, stat, sys
root = os.path.join(sys.argv[1], "pack", "moved")
receipt = json.load(open(os.path.join(root, "manifest.json")))
raw = open(os.path.join(root, "project.json"), "rb").read()
assert hashlib.sha256(raw).hexdigest() == receipt["project_sha256"]
doc = json.loads(raw)
canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
assert hashlib.sha256(canonical.encode()).hexdigest() == receipt["revision"], "revision"
listed = {row["path"]: row for row in receipt["assets"]}
assert sorted(listed) == sorted("assets/" + n for n in os.listdir(os.path.join(root, "assets")))
for path, row in listed.items():
    whole = os.path.join(root, path)
    data = open(whole, "rb").read()
    assert len(data) == row["bytes"] and hashlib.sha256(data).hexdigest() == row["sha256"], path
    assert os.path.basename(path).startswith(row["sha256"] + ".")
    assert stat.S_IMODE(os.stat(whole).st_mode) & 0o077 == 0, path
assert doc["media"]["a"] == doc["media"]["t"], "equal files are kept once"
assert doc["media"]["w"]["font_sha256"] == hashlib.sha256(b"font").hexdigest()
assert listed[doc["media"]["w"]["font"]]["postscript"] == "TestFace-Bold"
child = json.load(open(os.path.join(root, doc["media"]["c"]["path"])))
assert os.path.exists(os.path.join(root, "assets", child["media"]["b"]))
assert not [n for n in os.listdir(os.path.dirname(root)) if n.startswith(".motion-")]
print("the package agrees with Python")
