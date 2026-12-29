"""What a reader copies from docs/port/stage.md is what tests/stagelayout.vel runs."""
import os

home = os.path.dirname(os.path.abspath(__file__))
text = open(os.path.join(home, "..", "docs", "port", "stage.md")).read()
code = [part.split("```")[0] for part in text.split("```vela\n")[1:]]
mine = [part for part in code if part.startswith("v = vector()\nstagelayout.")]
assert len(mine) == 1, "docs/port/stage.md has no example of stagelayout"
body = "".join("    " + line + "\n" for line in mine[0].splitlines())
assert body in open(os.path.join(home, "stagelayout.vel")).read(), "docs/port/stage.md and tests/stagelayout.vel have different examples"
print("stagelayout ok")
