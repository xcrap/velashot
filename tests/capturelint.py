"""Films with a stage under --lint, through the tool that the launcher starts for them."""
import json
import os
import shutil
import subprocess
import sys

stage = os.path.abspath(sys.argv[1])
run = os.path.join(stage, "run")
box = os.path.join(stage, "lint")


def lint(*args, scene=True, own=False):
    shutil.rmtree(box, ignore_errors=True)
    os.mkdir(box)
    env = dict(os.environ, VELASHOT_SCENE=os.path.join(box, "words") if scene else "")
    head = [run] if own else [run, "tool", run]
    return subprocess.run([*head, "--lint", *args], env=env, capture_output=True, text=True, timeout=60)


def report(*args, status):
    got = lint("--json", *args)
    assert got.returncode == status, (args, got.returncode, got.stdout[-900:], got.stderr)
    assert got.stdout.count("\n") == 1, got.stdout
    return json.loads(got.stdout)


# A clean film.
got = lint("--jobs", "3")
assert got.returncode == 0 and got.stdout.startswith("CLEAN (60 frames, 0 findings, ") and got.stdout.endswith("pixels: clean\n"), got
clean = report(status=0)
assert clean["clean"] is True and clean["frames"] == 60 and clean["findings"]["total"] == 0 and clean["groups"] == [], clean
assert clean["pixels"] == {"frames": 60, "width": 480, "height": 270, "defects": []} and clean["audio_qa"] is None, clean

# A line that nobody can read for a third of a second, and one that pops in. How many
# processes draw does not change what is found.
seen = None
for jobs in ("1", "4", "7"):
    bad = report("--set", "kind=1", "--jobs", jobs, status=1)
    bad["elapsed_ms"] = 0
    seen = seen or bad
    assert bad == seen, jobs
rows = {(g["rule"], g["item"]): g for g in seen["groups"]}
low = rows["contrast_low", '"Low contrast"']
assert (low["first_frame"], low["last_frame"], low["count"]) == (20, 39, 20) and low["time"] == "00:00.333" and low["time_ns"] == 333333333, low
assert abs(low["bbox"]["x"] - 100) < 1 and abs(low["bbox"]["y"] - 200) < 8 and "contrast 1." in low["detail"], low
pop = rows["pop-in", '"Popped in"']
assert (pop["first_frame"], pop["last_frame"], pop["count"]) == (45, 45, 1) and abs(pop["bbox"]["y"] - 300) < 8, pop
assert rows["pop-out", '"Low contrast"']["first_frame"] == 40, rows
# The numbers of upstream's report agree with the rows.
assert seen["findings"]["contrast"] == 20 and seen["findings"]["motion"] == sum(g["count"] for g in seen["groups"] if g["rule"] != "contrast_low"), seen["findings"]
assert [d["frame"] for d in seen["defects"] if d["rule"] == "contrast_low"] == list(range(20, 40)) and seen["clean"] is False
told = lint("--set", "kind=1")
assert told.returncode == 1 and told.stderr == "", told
line = [x for x in told.stdout.splitlines() if "contrast_low" in x][0]
assert line.startswith('00:00.333  f20..f39 ') and '"Low contrast"  at 100, ' in line and "  20x  1 text run(s) below WCAG" in line, line
assert "\nFAILED (" in told.stdout and told.stdout.endswith("pixels: clean\n"), told.stdout

# Only a part of the film. The first frame of a part has nothing before it to pop from.
part = report("--set", "kind=1", "--from", "f40", "--to", "f50", status=1)
assert part["frames"] == 10 and [(g["rule"], g["first_frame"]) for g in part["groups"]] == [("pop-in", 45)], part
assert report("--set", "kind=1", "--beat", "Open", "--to", "f20", status=0)["frames"] == 20

# The first finding ends the check, before the sound and the pixels.
fast = report("--set", "kind=1", "--set", "loud=3", "--fail-fast", status=1)
assert fast["pixels"] is None and fast["audio_qa"] is None and [g["rule"] for g in fast["groups"]][0] in ("contrast_low", "pop-in") and fast["frames"] <= 22, fast
assert not os.path.exists(os.path.join(box, "words.sound"))

# The second stage of a frame is a film of its own.
two = report("--set", "kind=2", status=1)
assert len(two["stages"]) == 2 and two["stages"][0]["clean"] is True and two["stages"][1]["clean"] is False and two["frames"] == 60, two
assert {g["stage"] for g in two["groups"]} == {1} and ("contrast_low", 10, 59) in {(g["rule"], g["first_frame"], g["last_frame"]) for g in two["groups"]}, two["groups"]
told = lint("--set", "kind=2").stdout
assert "\nstage 1: CLEAN (" in told and "\nstage 2: FAILED (" in told and "  stage 2  " in told, told

# stage.base and stage.top without stage.show.
assert ("contrast_low", 0, 59) in {(g["rule"], g["first_frame"], g["last_frame"]) for g in report("--set", "kind=4", status=1)["groups"]}

# A change of everything, and the same where the film says that it cuts.
assert {g["first_frame"] for g in report("--set", "kind=5", status=1)["groups"]} == {30}
assert report("--set", "kind=5", "--set", "cut=500", status=0)["clean"] is True

# Too many shapes are a finding, and the film goes on. Without --lint they end it.
many = report("--set", "kind=6", status=1)
assert [(g["rule"], g["first_frame"], g["last_frame"]) for g in many["groups"] if g["rule"] == "dropped_shapes"] == [("dropped_shapes", 12, 12)], many["groups"]
assert many["pixels"] == {"stopped": True} and many["frames"] == 60, many

# The lens and the grade reach the rules.
far = report("--set", "kind=8", status=1)["groups"]
assert [(g["rule"], g["item"], g["first_frame"], g["last_frame"]) for g in far] == [("clip_violation", '"Tilted offscreen"', 0, 59)], far
dull = report("--set", "kind=7", status=1)["groups"]
assert [(g["rule"], g["item"], g["first_frame"], g["last_frame"]) for g in dull] == [("contrast_low", '"Harbor at dawn"', 20, 39)], dull
got = lint("--set", "kind=9")
assert got.returncode == 1 and "call stage.begin before stage.show" in got.stderr, got

# The sound: upstream's gate, which --no-audio leaves out.
loud = report("--set", "loud=1.2", status=1)
assert loud["findings"]["audio"] == 1 and loud["audio_qa"]["checks"]["true_peak"] is False and [d["rule"] for d in loud["defects"]] == ["audio_gate"], loud
assert loud["audio_qa"]["true_peak_dbtp"] > 1.4, "a mix above full scale is not cut before it is measured"
assert report("--set", "loud=1.2", "--no-audio", status=0)["audio_qa"] is None
fine = report("--set", "loud=0.2", status=0)
assert fine["audio_qa"]["checks"]["lufs"] is True, fine["audio_qa"]
told = lint("--set", "loud=0.2").stdout
assert "\naudio_qa " in "\n" + told, told

# No stage in the film or no tool: today's checks, which say what they left out.
for own, args in ((False, ("--set", "kind=3")), (True, ("--jobs", "2"))):
    got = lint(*args, own=own, scene=not own)
    assert got.returncode == 0 and "lint: 60 frames are clean" in got.stdout and "note: only the pixels and the sound were checked. The 2D rules need" in got.stdout, got
    got = json.loads(lint("--json", *args, own=own, scene=not own).stdout)
    assert got["clean"] is True and got["frames"] == 60 and got["defects"] == [] and len(got["warnings"]) == 1 and got["audio"] is None, got
got = lint("--json", "--set", "kind=3", "--set", "loud=1.2")
assert got.returncode == 1 and json.loads(got.stdout)["findings"] == {"total": 1, "pixels": 0, "audio": 1}, got
got = lint("--set", "kind=3", "--set", "loud=1.2")
assert got.returncode == 1 and "defect sound: the true peak clips" in got.stdout and "lint found defects" in got.stderr, got

# A wrong argument is told once, and the exit status is that of a failure.
got = lint("--set", "nothing=1")
assert got.returncode == 1 and got.stdout == "" and got.stderr.count("nothing") == 1, got
print("lint ok")
