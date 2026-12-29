"""Runs a film with --dump-layout and then the tool on what it left, as the launcher does."""
import json
import os
import subprocess
import sys

stage = sys.argv[1]
run = os.path.join(stage, "run")
scene = os.path.join(stage, "words")


def dump(*args, env=True):
    for f in (scene, scene + ".json"):
        if os.path.exists(f):
            os.remove(f)
    film = subprocess.run([run, "--size", "640x360", *args], env=dict(os.environ, **({"VELASHOT_SCENE": scene} if env else {})), capture_output=True, text=True, timeout=20)
    if film.returncode:
        return film.stderr
    tool = subprocess.run([run, stage, scene, *args], env=dict(os.environ, VELASHOT_TEST_TOOL="1"), capture_output=True, text=True, timeout=20)
    assert tool.returncode == 0, tool.stderr
    return tool.stdout


one = json.loads(dump("--dump-layout", "f30", "--json"))
assert (one["title"], one["frame"], one["time_ns"], one["beat"]) == ("Layout", 30, 500000000, "Card"), one
assert one["viewport"]["width_px"] == 640 and one["timeline"]["total_frames"] == 120
assert [b["name"] for b in one["timeline"]["beats"]] == ["Open", "Card"]
assert [r["text"] for r in one["runs"]] == ['Hello "you"'] and one["lens"]["active"] is False
card = [t for t in one["tags"] if t["name"] == "card"][0]
assert card["rect"] == {"x": 130, "y": 80, "w": 200, "h": 60}, card

many = json.loads(dump("--json", "--dump-layout", "f10..=f12, 1s"))["frames"]
assert [f["frame"] for f in many] == [10, 11, 12, 60] and [f["tags"][0]["rect"]["x"] for f in many] == [110, 111, 112, 160]
# A list of one frame is still a list.
assert len(json.loads(dump("--dump-layout", "f1..f2", "--json"))["frames"]) == 1

lens = json.loads(dump("--dump-layout", "f0", "--json", "--set", "kind=1"))
assert lens["lens"]["active"] is True and lens["lens"]["pitch_deg"] == -13

# Two stages in one frame, the inner one first.
both = json.loads(dump("--dump-layout", "f0", "--json", "--set", "kind=2"))["frames"]
assert [[t["name"] for t in f["tags"]] for f in both] == [["inside"], ["card"]]

# stage.base and stage.top, as films with stamps of their own call them, are one stage.
parts = json.loads(dump("--dump-layout", "f30", "--json", "--set", "kind=4"))
assert {k: v for k, v in parts.items() if k != "parameters"} == {k: v for k, v in one.items() if k != "parameters"}, parts
# A layout with items missing would look like a right one.
assert "s the frame has " in dump("--dump-layout", "f0", "--set", "kind=5")

table = dump("--dump-layout", "f0,f1")
assert table.count("layout @ ") == 2 and "\n\n" in table and "Hello" in table, table

for args, why in ((("--dump-layout", "f0", "--set", "kind=3"), "f0 shows no stage"), (("--dump-layout", "f4..f4"), "requires START < END"), (("--dump-layout", "f0,"), "missing timestamp")):
    said = dump(*args)
    assert why in said, said
assert "needs the launcher" in dump("--dump-layout", "f0", env=False)
print("layouts ok")
