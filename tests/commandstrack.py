"""The exit status and the output of the track command, as another program sees them."""
import json
import subprocess
import sys

stage = sys.argv[1]


def track(*args):
    p = subprocess.run([f"{stage}/run", *args], cwd=stage, capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout, p.stderr


code, out, err = track("--input", "pan.mp4", "--to", "3", "--roi", "48,48,144,144")
assert code == 0 and out.count("\n") == 1 and err == "", (code, out, err)
doc = json.loads(out)
assert [f["frame"] for f in doc["frames"]] == [0, 1, 2] and doc["model"] == "similarity"
assert doc["frames"][0]["motion"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

code, out, err = track("--input", "pan.mp4", "--to", "0", "--roi", "48,48,144,144")
assert (code, json.loads(out)) == (2, {"error": "invalid_range"}), (code, out)
code, out, err = track("--input", "gone.mp4", "--to", "3", "--roi", "48,48,144,144")
assert (code, json.loads(out)) == (1, {"error": "input_unavailable"}), (code, out)
code, out, err = track("--to", "3")
assert code == 2 and json.loads(out)["error"] == "invalid_arguments", (code, out)
code, out, err = track("--help")
assert code == 0 and out.startswith("usage: velashot track"), (code, out)
