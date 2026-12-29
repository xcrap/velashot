# The hashes and the first hits, checked without Vela.
import hashlib, json, sys
lines = open(sys.argv[1] + "/out.txt", encoding="utf-8").read().splitlines()
for line in lines[:2]:
    face = json.loads(line)
    assert hashlib.sha256(open(face["path"], "rb").read()).hexdigest() == face["sha256"], face
found = json.loads(lines[2])
assert found["ok"] and found["truncated"] and len(found["fonts"]) == 3, found
assert found["fonts"][0]["postscript"] == "HelveticaNeue", found
assert all(f["available"] and f["family"] == "Helvetica Neue" for f in found["fonts"]), found
assert sum(line.startswith("face\t") for line in lines) > 200
