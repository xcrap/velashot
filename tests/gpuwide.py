# The shader must be what the packages give, a package that cannot be translated
# must be named, and a machine without a GPU gets a reason, not a picture.
import os, shutil, subprocess, sys, tempfile

stage = sys.argv[1]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
shaders = "native/mac/shaders"

run = subprocess.run([sys.executable, f"{root}/{shaders}/translate.py", "--check"], capture_output=True, text=True)
assert run.returncode == 0, run.stdout + run.stderr

with tempfile.TemporaryDirectory(dir=stage) as copy:
    shutil.copytree(f"{root}/packages", f"{copy}/packages")
    shutil.copytree(f"{root}/{shaders}", f"{copy}/{shaders}")
    path = f"{copy}/packages/tracewide/tracewide.vel"
    text = open(path).read()
    mark = "fn finite(x: f64) -> bool {\n"
    assert mark in text, "tracewide.finite is gone: choose another function here"
    with open(path, "w") as f:
        f.write(text.replace(mark, mark + '    print("no such thing on a GPU")\n'))
    check = subprocess.run([sys.executable, f"{copy}/{shaders}/translate.py", "--check"], capture_output=True, text=True)
    assert check.returncode == 1, "an old shader went unnoticed"
    made = subprocess.run([sys.executable, f"{copy}/{shaders}/translate.py"], capture_output=True, text=True)
    assert made.returncode == 0 and "print" in made.stderr, made.stderr
    first = open(f"{copy}/{shaders}/wide.metal").readline()
    assert first.startswith("// stale: ") and "print" in first, first

# The native part alone, as the launcher's tests copy it, builds with the shader it has.
with tempfile.TemporaryDirectory(dir=stage) as copy:
    shutil.copytree(f"{root}/{shaders}", f"{copy}/{shaders}")
    before = open(f"{copy}/{shaders}/wide.metal").read()
    alone = subprocess.run([sys.executable, f"{copy}/{shaders}/translate.py"], capture_output=True, text=True)
    assert (alone.returncode, alone.stdout, alone.stderr) == (0, "", ""), alone.stdout + alone.stderr
    assert open(f"{copy}/{shaders}/wide.metal").read() == before, "a shader without its packages changed"

run = subprocess.run([stage + "/run"], env={**os.environ, "VELASHOT_NO_GPU": "1"}, capture_output=True, text=True)
assert run.returncode == 0, run.stderr
assert run.stdout.startswith("skipped: VELASHOT_NO_GPU"), run.stdout

if not open(stage + "/out.txt").read().startswith("skipped"):
    run = subprocess.run([stage + "/run", stage, "stop", "--gpu"], input="next\n", capture_output=True, text=True)
    assert run.returncode == 0 and run.stdout.endswith("stop ok\n"), run.stdout + run.stderr
