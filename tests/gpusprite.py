# `--gpu` is the switch, and without a GPU the CPU steps in and says so. That the kernels
# are what the packages give is checked by gpuliquid.py.
import os, subprocess, sys

stage = sys.argv[1]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(*args, **more):
    r = subprocess.run([stage + "/run", root, *args], env={**os.environ, **more}, capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


for args in ((), ("switch",), ("switch", "--gpu")):
    code, out, err = run(*args, VELASHOT_NO_GPU="1")
    assert code == 0 and (out == "switch ok\n" if args else out.startswith("skipped: ")), out + err
    assert err.count("VELASHOT_NO_GPU turns the GPU off") == 1, err
if not open(stage + "/out.txt").read().startswith("skipped"):
    for args in (("switch",), ("switch", "--gpu")):
        code, out, err = run(*args)
        assert (code, out, err) == (0, "switch ok\n", ""), out + err
