"""Read the projects packages/projectdoc wrote with Python's json and compare them with
upstream's files: the same values in the same order, spelled as json.dumps spells them."""
import hashlib, json, os, sys

stage = sys.argv[1]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
folder = os.path.join(root, "tests", "projects")
rows = [line.split() for line in open(os.path.join(stage, "revisions.txt"))]
assert len(rows) == 14
for name, revision in rows:
    source = json.load(open(os.path.join(folder, name + ".json"), encoding="utf-8"))
    written = open(os.path.join(stage, "written-" + name + ".json"), encoding="utf-8").read()
    assert written == json.dumps(source, ensure_ascii=False, indent=2) + "\n", name
    canonical = json.dumps(source, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(canonical.encode()).hexdigest() == revision, name
print(len(rows), "projects agree with Python")
