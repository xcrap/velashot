"""The boarding card is clean under --lint, and the document's joined font is the film's."""
import os
import shutil
import subprocess
import sys

stage = os.path.abspath(sys.argv[1])
home = os.path.dirname(os.path.abspath(__file__))
run = os.path.join(stage, "run")
box = os.path.join(stage, "lint")
for more in ([], ["--samples", "1"]):
    shutil.rmtree(box, ignore_errors=True)
    os.mkdir(box)
    env = dict(os.environ, VELASHOT_SCENE=os.path.join(box, "words"))
    got = subprocess.run([run, "tool", run, "--lint", "--jobs", "2", *more], env=env, cwd=stage, capture_output=True, text=True, timeout=60)
    assert got.returncode == 0 and got.stdout.startswith("CLEAN (180 frames, 0 findings, "), (more, got.stdout[-1500:], got.stderr[-500:])

# The document names the same font by a path from the project's own folder.
text = open(os.path.join(home, "..", "docs", "port", "stage.md")).read()
code = [part.split("```")[0] for part in text.split("```vela\n")[1:]]
mine = [part for part in code if part.startswith("plain = font.openWeight(")]
assert len(mine) == 1, "docs/port/stage.md has no example of joined letters"
film = open(os.path.join(home, "stageflight.vel")).read().replace("../../../fonts/", "fonts/").replace('face, "å")', 'face, "")')
assert "".join("    " + line + "\n" for line in mine[0].splitlines()) in film, "docs/port/stage.md and tests/stageflight.vel have different examples"
print("stageflight ok")
