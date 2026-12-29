"""The contract read by Python: whole, written twice the same, and the text of the original.
The digest is that of the 89,275 bytes in upstream's src/project/schema/schema_*.blood, where
the program is called bloodshot and the guide to cloth is docs/cloth.md."""
import hashlib, json, os, sys
stage = sys.argv[1]
ours = open(os.path.join(stage, "schema.json"), encoding="utf-8").read()
doc = json.loads(ours)
assert json.load(open(os.path.join(stage, "schema.pretty.json"), encoding="utf-8")) == doc
theirs = ours.replace("velashot ", "bloodshot ").replace("docs/guide/cloth.md", "docs/cloth.md").encode()
assert len(theirs) == 89275
assert hashlib.sha256(theirs).hexdigest() == "cbd8934acfd13d82e9dd1f773e0268d0ad5c427719ac981a0917677e01284ab9"
print("the contract is whole:", len(doc), "sections")
