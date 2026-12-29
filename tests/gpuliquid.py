# The kernels must be what the packages give, a package that cannot be translated must be
# named, `--gpu` is the switch, and without a GPU the CPU steps in and says so.
import os, shutil, subprocess, sys, tempfile

stage = sys.argv[1]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
shaders = "native/mac/shaders"


def translate(where, *more):
    r = subprocess.run([sys.executable, "-B", f"{where}/{shaders}/translate.py", *more], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


code, said = translate(root, "--check")
assert code == 0, said

with tempfile.TemporaryDirectory(dir=stage) as copy:
    shutil.copytree(f"{root}/packages", f"{copy}/packages")
    shutil.copytree(f"{root}/{shaders}", f"{copy}/{shaders}")
    path = f"{copy}/packages/liquidgrid/liquidgrid.vel"
    text = open(path).read()
    mark = "fn advect("
    assert mark in text, "liquidgrid.advect is gone: choose another function here"
    start = text.index("{\n", text.index(mark)) + 2
    with open(path, "w") as f:
        f.write(text[:start] + '    for c in 0..1 { print("no such thing on a GPU") }\n' + text[start:])
    code, said = translate(copy, "--check")
    assert code == 1, "old kernels went unnoticed"
    code, said = translate(copy)
    first = open(f"{copy}/{shaders}/solve_liquid.metal").readline()
    assert code == 0 and "liquid: advect (liquidgrid.advect)" in said and first.startswith("// stale: advect"), said + first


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
