"""The contract read by Python: whole, written twice the same, and the text of the original.
The digest is that of the 89,939 bytes in upstream's src/project/schema/schema_*.blood, where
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
assert len(theirs) == 89939
assert hashlib.sha256(theirs).hexdigest() == "d9d319f6d066bc242e857789380dfcbd41c09abac4b6c82b90a9a00e68271f65"
print("the contract is whole:", len(doc), "sections")
