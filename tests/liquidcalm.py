# A fine liquid with a band and without liquid.calm gets one line that names the setting,
# on standard error and once for a run. With the setting there is none.
import os, subprocess, sys

stage = sys.argv[1]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def said(mode):
    r = subprocess.run([stage + "/run", root, mode], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout == "", r.stdout + r.stderr
    return r.stderr


line = said("speak")
assert line.count("\n") == 1 and line.startswith("liquid: ") and "o[liquid.calm] = 1" in line, line
assert said("calm") == ""
