"""Boxes that `pyrofield` must refuse, each with its reason."""
import subprocess, sys

stage = sys.argv[1]
want = {
    "seventeen": "pyrofield: 16 boxes to cut out are the most",
    "feather": "pyrofield: the feather of a box cannot be negative",
    "flat": "pyrofield: a box to cut out needs a size and a pose that is not flat",
}
for case, reason in want.items():
    got = subprocess.run([stage + "/run", "root", case], cwd=stage, capture_output=True, text=True)
    if got.returncode == 0:
        sys.exit("%s was accepted" % case)
    if reason not in got.stdout + got.stderr:
        sys.exit("%s: %r instead of %r" % (case, got.stdout + got.stderr, reason))
