"""The switches of the renderer come from upstream's settings, with its errors, and the
layers of a 3D picture from --aov-dir or BLOODSHOT_AOV_DIR."""
import os
import subprocess
import sys

stage = os.path.abspath(sys.argv[1])
run = os.path.join(stage, "run")
clean = {k: v for k, v in os.environ.items() if not k.startswith("BLOODSHOT_")}


def film(*more, code=0, **settings):
    env = dict(clean, **{"BLOODSHOT_" + k: v for k, v in settings.items()})
    got = subprocess.run([run, *more], cwd=stage, env=env, capture_output=True, text=True, timeout=30)
    assert got.returncode == code, (more, settings, got.stdout, got.stderr)
    return got


def still(name, *more, **settings):
    got = film("--still", name, "--size", "64x36", "--spp", "2", *more, **settings)
    return open(os.path.join(stage, name), "rb").read(), got.stderr


# Upstream's ranges and texts. An empty value is none.
whole = "BLOODSHOT_BOUNCES must be an integer in 1..=32"
error = "BLOODSHOT_ADAPTIVE_ERROR must be a finite number in 0..=0.5"
glossy = "BLOODSHOT_FILTER_GLOSSY must be a finite number in 0..=10"
for name, value, why in [("BOUNCES", "0", whole), ("BOUNCES", "33", whole), ("BOUNCES", "+2", whole), ("BOUNCES", "2 ", whole),
                         ("BOUNCES", "99999999999999999999999", whole), ("ADAPTIVE_ERROR", "0.51", error), ("ADAPTIVE_ERROR", "nan", error),
                         ("ADAPTIVE_ERROR", " 0.1", error), ("ADAPTIVE_ERROR", "-0.1", error), ("FILTER_GLOSSY", "10.5", glossy),
                         ("FILTER_GLOSSY", "1x", glossy), ("LIGHT_TREE", "2", "BLOODSHOT_LIGHT_TREE must be auto, 0, or 1"),
                         ("SPP", "0", "BLOODSHOT_SPP must be an integer in 1..=1024"), ("SPP", "1025", "BLOODSHOT_SPP must be an integer in 1..=1024")]:
    got = film("--still", "x.png", "--set", "flat=1", code=1, **{name: value})
    assert why in got.stderr and "setup" not in got.stderr, (name, value, got.stderr)
flat, _ = still("flat.png", "--set", "flat=1")
same, _ = still("flat2.png", "--set", "flat=1", BOUNCES="", ADAPTIVE_ERROR="", FILTER_GLOSSY="", LIGHT_TREE="", SPP="", GPU_INFO="", AOV_DIR="")
assert flat == same
for value in ["0.5", "+5e-1", ".5", "-0", "0.50000000001"]:
    film("--still", "x.png", "--set", "flat=1", "--size", "64x36", ADAPTIVE_ERROR=value)

# Where the layers go.
long = "a" * 4032
for more, settings, why in [(["--aov", "albedo"], {}, "--aov needs --aov-dir or --stills"),
                            (["--aov-dir", "p", "--aov", "albedo, colour"], {}, "unknown --aov channel 'colour' (expected albedo,normal,roughness"),
                            ([], {"AOV_DIR": "p", "AOV": "x"}, "unknown BLOODSHOT_AOV channel 'x' (expected albedo,normal,roughness"),
                            ([], {"AOV_DIR": long}, "BLOODSHOT_AOV_DIR path is too long"),
                            ([], {"AOV_DIR": "flat.png"}, "BLOODSHOT_AOV_DIR is not a directory"),
                            (["--aov-dir", "flat.png/x"], {}, "creating --aov-dir")]:
    got = film("--still", "x.png", "--set", "flat=1", *more, code=1, **settings)
    assert why in got.stderr and "setup" not in got.stderr, (more, got.stderr)
got = film("--stills", "p", "--at", "f0", "--views", "0,90", "--aov", "albedo", "--set", "flat=1", code=1)
assert "--aov cannot go with --views" in got.stderr, got.stderr
# Whoever names the layers waits for all of them.
got = film("--stills", "s", "--at", "f0", "--aov", "albedo", "--aov", " depth,light_groups", "--set", "flat=1", "--size", "64x36", code=1)
assert "frame 0 has no albedo layer" in got.stderr, got.stderr
got = film("--lint", "--aov-dir", "p", "--set", "flat=1", code=1)
assert "not of a window or --lint" in got.stderr, got.stderr
assert not os.path.exists(os.path.join(stage, "p"))
# Without a scene there are no layers, but the folder is made. Without a folder the list does nothing.
film("--still", "x.png", "--set", "flat=1", "--aov-dir", "some/where//")
assert os.listdir(os.path.join(stage, "some/where")) == []
film("--still", "x.png", "--set", "flat=1", AOV="nonsense")

# The switches are part of the key of --resume, and what only says more is not.
stills = ["--stills", "kept", "--at", "f0,f3", "--set", "flat=1", "--size", "64x36", "--resume"]
film(*stills, BOUNCES="2")
got = film(*stills, BOUNCES="2", GPU_INFO="1", AOV_DIR="elsewhere")
assert got.stderr.count("is there") == 2, got.stderr
for settings in [{}, {"BOUNCES": "3"}, {"BOUNCES": "2", "LIGHT_TREE": "1"}]:
    got = film(*stills, code=1, **settings)
    assert "other settings" in got.stderr, got.stderr

# How long the parts took, for every picture.
_, said = still("t.png", "--set", "plain=1", GPU_INFO="1")
line, = [l for l in said.splitlines() if l.startswith("stages: f0 ")]
parts = dict(w.split("=") for w in line.split()[2:])
assert list(parts) == ["plan_ms", "trace_ms", "merge_ms", "denoise_ms", "overlay_ms", "paint_ms", "total_ms"], line
assert abs(sum(float(v) for k, v in parts.items() if k != "total_ms") - float(parts["total_ms"])) < 0.5, line
assert "stages: finish_ms=" in said, said

# The switches change a picture, of either renderer.
def picture(*more, **settings):
    return still("now.png", *more, **settings)[0]


for plain in ("0", "1"):
    scene = ["--set", "plain=" + plain, "--samples", "2"]
    usual = picture(*scene)
    for name, value in [("BOUNCES", "1"), ("DENOISE", "2")]:
        assert picture(*scene, **{name: value}) != usual, (plain, name)
    # --spp goes first.
    assert picture(*scene, SPP="7") == usual
    film("--still", "seven.png", "--size", "64x36", *scene, SPP="7")
    film("--still", "too.png", "--size", "64x36", *scene, "--spp", "7")
    seven, too = (open(os.path.join(stage, n), "rb").read() for n in ("seven.png", "too.png"))
    assert seven == too != usual, plain

    # The layers of the last tap, beside a picture that is the same to the bit. "id" and the
    # first seven are there for both scenes, and a wide one has more.
    for spare in ([], ["--gpu"]):
        kept = picture(*scene, *spare)
        assert picture(*scene, *spare, "--aov-dir", "layers" + plain, DENOISE="") == kept
    names = ["albedo", "depth", "id", "normal", "roughness"] + (["diffuse", "specular"] if plain == "1" else [])
    here = os.path.join(stage, "layers" + plain)
    assert sorted(os.listdir(here)) == sorted("f0_%s.exr" % n for n in names), os.listdir(here)
    film("--stills", "farm" + plain, "--at", "f0,f3", "--size", "64x36", "--spp", "2", *scene, "--aov", "albedo", "--aov", "depth,albedo")
    here = os.path.join(stage, "farm" + plain)
    assert sorted(os.listdir(here)) == ["f0.png", "f0_albedo.exr", "f0_depth.exr", "f3.png", "f3_albedo.exr", "f3_depth.exr"], os.listdir(here)

# --resume paints a frame again that lacks a layer, and only that one.
lost = os.path.join(stage, "again", "f3_depth.exr")
again = ["--stills", "again", "--at", "f0,f3", "--size", "64x36", "--spp", "2", "--set", "plain=1", "--samples", "2", "--aov", "albedo", "--aov", "depth,albedo", "--resume"]
film(*again)
before = open(lost, "rb").read()
os.remove(lost)
got = film(*again)
assert got.stderr.count("is there") == 1 and open(lost, "rb").read() == before, got.stderr
# A name that this scene has no layer for.
got = film("--stills", "none", "--at", "f0", "--size", "64x36", "--spp", "2", "--set", "plain=1", "--aov", "sky", code=1)
assert "frame 0 has no sky layer" in got.stderr, got.stderr

# A movie writes the layers of all its frames, also with workers.
film("--render", "m.mov", "--format", "prores422", "--size", "64x36", "--spp", "1", "--to", "f4", "--jobs", "2", "--set", "plain=1", "--aov-dir", "movie", "--aov", "normal")
assert sorted(os.listdir(os.path.join(stage, "movie"))) == ["f%d_normal.exr" % i for i in range(4)]

# Intel's denoiser is looked for before the scene is built, and then takes the place of our
# filter, with workers that are processes of their own.
got = subprocess.run([run, "--still", "x.png", "--size", "64x36"], cwd=stage, env=dict(clean, BLOODSHOT_DENOISE="oidn", BLOODSHOT_OIDN_LIB="/nowhere/lib.dylib"), capture_output=True, text=True, timeout=30)
assert got.returncode == 1 and "/nowhere/lib.dylib" in got.stderr and "setup" not in got.stderr, got.stderr
got = film("--scout", code=1, DENOISE="oidn", OIDN_LIB="/nowhere/lib.dylib")
assert "no film.subject marks" in got.stderr, got.stderr
got = subprocess.run([run, "--still", "x.png", "--size", "64x36"], cwd=stage, env=dict(clean, BLOODSHOT_DENOISE="oidn"), capture_output=True, text=True, timeout=30)
if got.returncode == 0:
    shots = ["--at", "f0,f1,f2,f3", "--size", "64x36", "--spp", "2", "--samples", "2"]
    for spare in ([], ["--jobs", "3"], ["--gpu"]):
        film("--stills", "clean" + str(len(spare)), *shots, *spare, DENOISE="oidn")
    film("--stills", "noisy", *shots)
    pictures = {d: [open(os.path.join(stage, d, "f%d.png" % f), "rb").read() for f in range(4)] for d in ("clean0", "clean2", "noisy")}
    assert pictures["clean0"] == pictures["clean2"], "the number of processes changes nothing"
    assert all(a != b for a, b in zip(pictures["clean0"], pictures["noisy"]))
else:
    print("skipped the denoiser: " + got.stderr)

# The tool that shows them reads them.
root = os.environ["VELASHOT_ROOT"]
sheet = subprocess.run([os.path.join(root, "tools/run.sh"), "measure", "aov-sheet", os.path.join(stage, "layers1"), "0", os.path.join(stage, "sheet.png"), "--panel-size", "64"], capture_output=True, text=True, timeout=120)
assert sheet.returncode == 0 and os.path.getsize(os.path.join(stage, "sheet.png")) > 1000, sheet.stdout + sheet.stderr
print("switches ok")
