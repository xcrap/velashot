"""Recordings that must be refused, each with the reason that Bloodshot gives."""
import subprocess, sys

stage = sys.argv[1]
want = {
    "none": "Set the folder of D3 optical shutters",
    "missing": "Missing or invalid D3 shutter: impact/f12.d3",
    "control": "Missing or invalid D3 shutter: impact/off-f6.d3",
    "broken": "Missing or invalid D3 shutter: impact/broken/f6.d3",
    "plume": "tracesmoke: an impact comes from recorded shutters, so use `impact`",
}
for case, reason in want.items():
    got = subprocess.run([stage + "/run", "root", case], cwd=stage, capture_output=True, text=True)
    if got.returncode == 0:
        sys.exit("%s was accepted" % case)
    if reason not in got.stdout + got.stderr:
        sys.exit("%s: %r instead of %r" % (case, got.stdout + got.stderr, reason))
