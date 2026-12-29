"""What stage says when a film uses groups in a way they do not work, and the example of docs/port/stage.md."""
import os
import subprocess
import sys

run = os.path.join(os.path.abspath(sys.argv[1]), "run")
says = {
    "deep": "stage: more than 64 groups in each other",
    "open": "stage: a group is still open. Every groupBegin and groupWhole needs a groupEnd",
    "end": "stage.groupEnd without an open group",
    "cut": "stage.groupClip belongs between groupBegin and groupEnd",
    "cuts": "stage: a group has one cut. Put a group into it for the next",
    "adjust": "stage.adjust filters the whole frame and does not belong in a groupWhole",
    "filter": "stage.filter belongs between layerBegin and layerEnd",
    "matte": "stage: the matte 1 and the layer it cuts belong in the same groupWhole",
}
for name, words in says.items():
    got = subprocess.run([run, "x", name], capture_output=True, text=True, timeout=20)
    assert got.returncode != 0 and words in got.stdout + got.stderr, (name, got.returncode, got.stdout, got.stderr)

home = os.path.dirname(os.path.abspath(__file__))
text = open(os.path.join(home, "..", "docs", "port", "stage.md")).read()
code = [part.split("```")[0] for part in text.split("```vela\n")[1:]]
mine = [part for part in code if part.startswith("stage.groupWhole(mut s, ")]
assert len(mine) == 1, "docs/port/stage.md has no example of groups"
body = "".join("    " + line + "\n" for line in mine[0].splitlines())
assert body in open(os.path.join(home, "stagegroup.vel")).read(), "docs/port/stage.md and tests/stagegroup.vel have different examples"
print("stagegroup ok")
