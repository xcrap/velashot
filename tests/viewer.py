# Windows of the viewer: a 3D file, a document with its data beside it, an EXR
# file, a movie, a pair to compare, and a film that has to be built first.
import json, os, stat, struct, subprocess, sys, zlib

stage = sys.argv[1]
def path(name): return os.path.join(stage, name)

def pixels(name):
    data = open(path(name), "rb").read()
    at, raw = 8, b""
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        if kind == b"IHDR": width, height, depth, color = struct.unpack(">IIBB", data[at + 8:at + 18])
        if kind == b"IDAT": raw += data[at + 8:at + 8 + size]
        at += size + 12
    raw, n, last, rows = zlib.decompress(raw), {2: 3, 6: 4}[color], None, []
    assert depth == 8
    stride = width * n
    for y in range(height):
        kind, line = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a = line[i - n] if i >= n else 0
            b = last[i] if last else 0
            c = last[i - n] if last and i >= n else 0
            if kind == 1: line[i] = (line[i] + a) & 255
            elif kind == 2: line[i] = (line[i] + b) & 255
            elif kind == 3: line[i] = (line[i] + (a + b) // 2) & 255
            elif kind == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        rows.append(bytes(line))
        last = line
    at = lambda x, y: tuple(rows[y][x * n:x * n + 3])
    at.size = (width, height)
    return at

# A project with one film, which this test program plays once it is "built".
root = path("project")
os.makedirs(os.path.join(root, ".build", "view"), exist_ok=True)
open(os.path.join(root, "tint.vel"), "w").write("\n// Tint. One flat color.\nimport film\n")
launcher = os.path.join(root, "velashot")
open(launcher, "w").write(f"""#!/bin/sh
root=$(cd "$(dirname "$0")" && pwd)
case "$1" in
    films) echo tint; echo broken ;;
    build) [ "$2" = tint ] || {{ echo "broken.vel:1:1 a mistake"; exit 1; }}
        printf '#!/bin/sh\\nexec "{path("run")}" "$@"\\n' > "$root/.build/$2"; chmod +x "$root/.build/$2" ;;
esac
""")
os.chmod(launcher, os.stat(launcher).st_mode | stat.S_IXUSR)
open(os.path.join(root, "broken.vel"), "w").write("// Broken.\n")

def view(shot, *args, good=True):
    done = subprocess.run([path("run"), "--root", root, *args, "--preview-shot", shot, "--jobs", "2"], capture_output=True, text=True, timeout=30, cwd=stage)
    assert (done.returncode == 0) == good, (args, done.stdout, done.stderr)
    return done.stderr

# The window is 232 + 960 + 264 points wide and twice that in pixels.
def close(got, want, off=3): return max(abs(a - b) for a, b in zip(got, want)) <= off

# The film was not built, and its beat and parameter arrive. Frame 20 is half red.
view("film.png", "tint", "--at", "f20", "--size", "320x180")
assert os.path.exists(os.path.join(root, ".build", "tint"))
at = pixels("film.png")
assert at.size[0] == 2 * (232 + 960 + 264), at.size
assert close(at(464 + 960, 540), (188, 188, 0)), at(464 + 960, 540)

# Cmd-R builds again and keeps frame 7 and the green that somebody set.
os.remove(os.path.join(root, ".build", "tint"))
done = subprocess.run([path("run"), "--reload", root, "--size", "320x180", "--jobs", "2"], capture_output=True, text=True, timeout=30, cwd=stage)
assert done.returncode == 0 and "tint changed: --set green=1" in done.stdout, (done.stdout, done.stderr)
assert os.path.exists(os.path.join(root, ".build", "tint"))
at = pixels("again.png")
assert at(464 + 960, 540)[1] == 255 and close(at(464 + 960, 540), (117, 255, 0), 4), at(464 + 960, 540)

error = view("no.png", "broken", good=False)
assert "a mistake" in error, error
assert "no film or file" in view("no.png", "nothing.png", good=False)
assert "unsupported file" in view("no.png", "project/tint.vel", good=False)

# A picture keeps its size below full HD and fills the stage.
view("exr.png", "blue.exr")
at = pixels("exr.png")
assert close(at(464 + 960, 540), (0, 0, 188)), at(464 + 960, 540)

# The red box stands left and the blue one right. The wall is not there.
view("glb.png", "model.glb", "--size", "480x270")
at = pixels("glb.png")
def pair(at):
    found = {"red": [], "blue": []}
    for y in range(200, 900, 4):
        for x in range(470, 2370, 4):
            r, g, b = at(x, y)
            if r > 70 and r > 2.5 * max(g, b): found["red"].append(x)
            if b > 60 and b > 2.5 * max(r, g): found["blue"].append(x)
    return found
seen = pair(at)
assert len(seen["red"]) > 500 and len(seen["blue"]) > 500, {k: len(v) for k, v in seen.items()}
middle = lambda v: sum(v) / len(v)
assert middle(seen["red"]) + 300 < middle(seen["blue"]), (middle(seen["red"]), middle(seen["blue"]))

# The same scene as a document with a .bin file.
data = open(path("model.glb"), "rb").read()
size = struct.unpack("<I", data[12:16])[0]
doc, body = json.loads(data[20:20 + size]), data[28 + size:]
os.makedirs(path("parts"), exist_ok=True)
open(path("parts/model.bin"), "wb").write(body)
doc["buffers"][0]["uri"] = "parts/model.bin"
doc["buffers"][0]["byteLength"] = len(body)
open(path("model.gltf"), "w").write(json.dumps(doc))
view("gltf.png", "model.gltf", "--size", "480x270")
again = pixels("gltf.png")
assert all(close(at(x, y), again(x, y), 1) for y in range(200, 900, 20) for x in range(470, 2370, 20))

# A movie of the film, and beside it the EXR file.
subprocess.run([path("run"), "--render", "tint.mov", "--size", "320x180", "--format", "prores4444"], check=True, capture_output=True, timeout=30, cwd=stage)
view("movie.png", "tint.mov", "--at", "f20")
at = pixels("movie.png")
assert close(at(464 + 960, 540), (188, 188, 0), 4), at(464 + 960, 540)
view("pair.png", "tint.mov", "--compare", "blue.exr", "--at", "f20")
at = pixels("pair.png")
assert close(at(464 + 400, 540), (188, 188, 0), 4), at(464 + 400, 540)
assert close(at(464 + 1500, 540), (0, 0, 188), 4), at(464 + 1500, 540)

# Nothing keeps running once a window has closed.
left = subprocess.run(["pgrep", "-f", path("run")], capture_output=True, text=True).stdout.split()
assert not left, left
print("viewer windows ok")
