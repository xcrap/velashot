# `--gpu` is the switch, and without a GPU the CPU steps in and says so. The kernels must be
# what the packages give, and no call of theirs may be one that Apple's compiler gets wrong.
import os, subprocess, sys

stage = sys.argv[1]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
shaders = root + "/native/mac/shaders"


def run(*args, **more):
    r = subprocess.run([stage + "/run", root, *args], env={**os.environ, **more}, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout, r.stderr


plain, err = run("switch")
assert plain.startswith("switch ") and not err, plain + err
for args in ((), ("switch", "--gpu")):
    out, err = run(*args, VELASHOT_NO_GPU="1")
    assert out == plain if args else out.startswith("skipped: "), out
    assert err.count("VELASHOT_NO_GPU turns the GPU off") == 1, err
if not open(stage + "/out.txt").read().startswith("skipped"):
    out, err = run("switch", "--gpu")
    assert out.startswith("switch ") and out != plain and not err, out + err
    out, err = run("guarded", "--gpu")
    assert out.strip() == "guarded looks ok" and not err, out + err
text = open(shaders + "/solve_look.metal").read()
assert not text.startswith("// stale"), text[:200]
