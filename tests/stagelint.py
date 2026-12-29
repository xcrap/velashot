"""The example of docs/port/stage.md and release_day.vel are clean under --lint."""
import os
import shutil
import subprocess
import sys

stage = os.path.abspath(sys.argv[1])
home = os.path.dirname(os.path.abspath(__file__))
run = os.path.join(stage, "run")
card = os.path.join(stage, "card")
parts = os.path.join(stage, "parts")
box = os.path.join(stage, "lint")
shutil.copy(run, card)
shutil.copy(run, parts)


def lint(film, frames, *args):
    shutil.rmtree(box, ignore_errors=True)
    os.mkdir(box)
    env = dict(os.environ, VELASHOT_SCENE=os.path.join(box, "words"))
    got = subprocess.run([run, "tool", film, "--lint", "--jobs", "2", *args], env=env, cwd=stage, capture_output=True, text=True, timeout=60)
    assert got.returncode == 0 and got.stdout.startswith(f"CLEAN ({frames} frames, 0 findings, "), (film, args, got.stdout[-1500:], got.stderr[-500:])


# What a reader copies is what is tested here.
text = open(os.path.join(home, "..", "docs", "port", "stage.md")).read()
code = text.split("```vela\n")[1].split("```")[0]
assert code.startswith("import clock\n") and "\nfn main() { film.run(" in code, code[:200]
body = code[code.index("const PHOTO"):code.index("fn main()")]
assert body in open(os.path.join(home, "stagelint.vel")).read(), "docs/port/stage.md and tests/stagelint.vel have different films"

lint(card, 360)
# The same with an open shutter, where a line must let go of the pixels before it moves.
lint(card, 360, "--samples", "8")
lint(run, 420)
lint(parts, 150)
print("stagelint ok")
