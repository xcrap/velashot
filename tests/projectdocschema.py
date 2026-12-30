"""The contract read by Python: whole, written twice the same, and the text of the original.
The digest is that of the 90,889 bytes in upstream's src/project/schema/schema_*.blood, where
the program is called bloodshot and the guide to cloth is docs/cloth.md."""
import hashlib, json, os, sys
stage = sys.argv[1]
ours = open(os.path.join(stage, "schema.json"), encoding="utf-8").read()
doc = json.loads(ours)
assert json.load(open(os.path.join(stage, "schema.pretty.json"), encoding="utf-8")) == doc
theirs = ours.replace("velashot ", "bloodshot ").replace("docs/guide/cloth.md", "docs/cloth.md").encode()
ramp = doc["effects"]["bounds"]["turbulent_displace"]["ramp"]["fields"]
assert ramp["axis"]["default"] == "y" and ramp["start_strength"]["default"] == 1
assert doc["landmarks"]["defaults"]["picture_threshold"] == 0.3
assert doc["landmarks"]["kinds"] == ["beat", "onset", "picture"]
assert "48 kHz" in doc["audio_gain"] and "gain_db" in doc["key_timing"]
assert len(theirs) == 90889
assert hashlib.sha256(theirs).hexdigest() == "d70bf150022c92a0d65ad81ac8f7ef19837e6dfcdab79901e070ebcde892c7f9"
print("the contract is whole:", len(doc), "sections")
