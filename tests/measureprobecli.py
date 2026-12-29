"""Read what tests/measureprobecli.vel printed and compare it with the source."""
import glob
import json
import os
import re
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
probe = json.loads(open(sys.argv[1] + "/out.txt").readline())
assert probe["schema"] == 1 and set(probe) == {"schema", "limits", "transfer", "materials", "camera", "env"}
two, three = probe["limits"]["two_d"], probe["limits"]["three_d"]
assert (two["max_quads"], two["layer_max"], two["particle_max_instances"]) == (4096, 64, 1 << 20)
assert (three["map_max_count"], three["sdf_max_cells"], three["material_words"]) == (2048, 1 << 22, 192)
assert len(probe["materials"]["map_slots"]) == 12 and len({s["word"] for s in probe["materials"]["map_slots"]}) == 12
assert len(probe["transfer"]["aov"]["all"]) == 21 and probe["transfer"]["aov"]["default"] == probe["transfer"]["aov"]["all"][:7]
assert probe["transfer"]["render"]["alpha_formats"] == ["prores4444", "vp9"]


def source(*patterns):
    return "".join(open(f, errors="replace").read() for p in patterns for f in glob.glob(os.path.join(root, p), recursive=True))


# Every variable that the code reads is in the list, and the list holds no other.
code = source("packages/**/*.vel", "tools/*.vel", "native/*.c", "native/mac/*.m")
read = set(re.findall(r'(?:setting|getenv)\("([A-Z0-9_]+)"', code))
shell = source("velashot")
told = {e["name"] for e in probe["env"]}
assert read <= told, "packages/measureprobecli does not list " + ", ".join(sorted(read - told))
for name in told - read:
    assert "${%s:-" % name in shell, name + " is read nowhere"

# Limits that other packages keep as plain numbers.
film, material = source("packages/film/film.vel"), source("packages/material/material.vel")
assert "n > %d || n %% 2" % two["canvas_max_dim"] in film
assert 'countOption("--spp", 0, 1, %d)' % three["max_spp"] in film
assert 'taps, 1, %d)' % two["max_shutter_taps"] in film
assert "count >= %d { return failure(\"--views" % three["max_view_sheet_cameras"] in film
assert "t[texture.width] > %d" % three["map_max_dim"] in material
print(len(told), "variables and all limits match the source")
