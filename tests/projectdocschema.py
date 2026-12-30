"""The contract read by Python: whole, written twice the same, and the text of the original.
The digest is that of the 89,608 bytes in upstream's src/project/schema/schema_*.blood, where
the program is called bloodshot and the guide to cloth is docs/cloth.md."""
import hashlib, json, os, sys
stage = sys.argv[1]
ours = open(os.path.join(stage, "schema.json"), encoding="utf-8").read()
doc = json.loads(ours)
assert json.load(open(os.path.join(stage, "schema.pretty.json"), encoding="utf-8")) == doc
theirs = ours.replace("velashot ", "bloodshot ").replace("docs/guide/cloth.md", "docs/cloth.md").encode()
ramp = doc["effects"]["bounds"]["turbulent_displace"]["ramp"]["fields"]
assert ramp["axis"]["default"] == "y" and ramp["start_strength"]["default"] == 1
assert len(theirs) == 89608
assert hashlib.sha256(theirs).hexdigest() == "ba25e31453fd3868b56b365a76eb41591bf456935011179ebc8209645fce56a4"
print("the contract is whole:", len(doc), "sections")
