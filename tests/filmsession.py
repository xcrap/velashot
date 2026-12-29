"""Parts of a picture in a session: only what was asked for is traced, the rest stays, and
the answer says why pixels outside may be old, as upstream's session does."""
import json
import os
import select
import struct
import subprocess
import sys
import time
import zlib

stage = os.path.abspath(sys.argv[1])
run = os.path.join(stage, "run")
box = os.path.join(stage, "session")
os.makedirs(box)
clean = {k: v for k, v in os.environ.items() if not k.startswith("BLOODSHOT_")}
W, H = 96, 54


def png(path):
    """Width, height and rows of pixels of an 8-bit PNG without a palette."""
    data = open(path, "rb").read()
    w, h, depth, kind = struct.unpack(">IIBB", data[16:26])
    assert depth == 8, path
    raw, at = b"", 8
    while at < len(data):
        n = struct.unpack(">I", data[at:at + 4])[0]
        if data[at + 4:at + 8] == b"IDAT":
            raw += data[at + 8:at + 8 + n]
        at += n + 12
    raw = zlib.decompress(raw)
    size = {2: 3, 6: 4}[kind]
    rows, last = [], bytearray(w * size)
    for y in range(h):
        f, row = raw[y * (w * size + 1)], bytearray(raw[y * (w * size + 1) + 1:(y + 1) * (w * size + 1)])
        for i in range(len(row)):
            a = row[i - size] if i >= size else 0
            b, c = last[i], last[i - size] if i >= size else 0
            if f == 4:
                p = a + b - c
                near = min((abs(p - a), 0, a), (abs(p - b), 1, b), (abs(p - c), 2, c))[2]
            row[i] = (row[i] + (0, a, b, (a + b) // 2, near if f == 4 else 0)[f]) & 255
        rows.append(row)
        last = row
    return [[bytes(r[x * size:x * size + size]) for x in range(w)] for r in rows]


def talk(*args, lines):
    done = subprocess.run([run, "--session", "--size", f"{W}x{H}", *args], input="".join(json.dumps(x) + "\n" for x in lines),
                          cwd=box, env=clean, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    said = [json.loads(x) for x in done.stdout.splitlines()]
    assert len(said) == len(lines), (said, done.stderr)
    return said


def put(**values):
    return {"cmd": "set", "values": values}


def draw(name, **more):
    return dict({"cmd": "render", "out": name + ".png", "at": "f4"}, **more)


def whole(name, *args):
    """The same picture from a run of its own."""
    path = os.path.join(box, "own-" + name + ".png")
    done = subprocess.run([run, "--still", path, "--at", "f4", "--size", f"{W}x{H}", *args], cwd=box, env=clean, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return png(path)


def patched(name, part, new, old):
    x, y, w, h = part
    got = png(os.path.join(box, name + ".png"))
    for j in range(H):
        for i in range(W):
            inside = x <= i < x + w and y <= j < y + h
            assert got[j][i] == (new if inside else old)[j][i], (name, i, j, inside)


for kind in "01":
    base = ("--set", "plain=" + kind)
    wide = kind == "0"
    # Objects of a wide scene count from 1, and a plain scene has materials.
    left = 2 if wide else 1
    said = talk(*base, lines=[
        draw("a", rect=[10, 10, 20, 12]),
        draw("b", rect=[10, 10, 20, 12]),
        put(green=0.9),
        draw("c", rect=[10, 10, 20, 12], pad=2),
        draw("d", object=left),
        draw("e"),
        put(left=-0.6),
        draw("f", object=left),
        put(lamp=40),
        draw("g", object=left),
        put(glow=0.3),
        draw("h", rect=[40, 20, 8, 8]),
        put(line=0.9),
        draw("i", rect=[40, 20, 8, 8]),
        put(eye=0.4),
        draw("j", rect=[40, 20, 8, 8]),
        draw("k", object=99),
        draw("l", rect=[0, 0, W, H]),
        draw("m", rect=[0, 0, 8, 8], at="f5"),
        dict(draw("n", rect=[0, 0, 8, 8], at="f5"), out="n.exr"),
        draw("o", rect=[0, 0, 8, 8], at="f5"),
    ])
    a, b, _, c, d, e, _, f, _, g, _, h, _, i, _, j, k, l, m, n, o = said
    assert a["mode"] == "full" and a["fallback_reason"] == "no_cached_frame" and a["traced_rect"] == [0, 0, W, H], a
    assert b["mode"] == "rect" and "fallback_reason" not in b and b["traced_rect"] == [10, 10, 20, 12] and b["changed"] is False, b
    assert b["traced_pct"] == round(100 * 240 / (W * H), 2) and b["may_be_stale_outside"] is False and b["stale_reasons"] == [], b
    red, green = whole("red" + kind, *base), whole("green" + kind, *base, "--set", "green=0.9")
    patched("a", [0, 0, W, H], red, red)
    patched("b", [0, 0, W, H], red, red)
    assert c["traced_rect"] == [8, 8, 24, 16] and c["changed"] and c["stale_reasons"] == [], c
    patched("c", c["traced_rect"], green, red)
    x, y, w, high = d["traced_rect"]
    assert d["mode"] == "object" and w * high * 3 < W * H, d
    # The ball is inside with its margin, so nothing of it is old. Its light on the floor may be.
    assert e["mode"] == "full" and e["changed_pct"] < 20, e
    patched("e", [0, 0, W, H], green, green)
    assert f["mode"] == "object" and f["stale_reasons"] == ["shadow_or_transform"] and f["may_be_stale_outside"], f
    assert f["traced_rect"][2] > w, "the part has to hold the place of the ball before"
    assert g["stale_reasons"] == ["emissive_or_light"], g
    assert h["mode"] == "rect" and "post_bloom_or_grade" in h["stale_reasons"] and "overlay_2d" not in h["stale_reasons"], h
    assert i["stale_reasons"][-2:] == ["post_bloom_or_grade", "overlay_2d"], i
    assert j["mode"] == "full" and j["fallback_reason"] == "camera_changed", j
    assert k["mode"] == "full" and k["fallback_reason"] == "object_not_found", k
    assert l["mode"] == "full" and l["fallback_reason"] == "region_covers_frame", l
    assert m["mode"] == "full" and m["fallback_reason"] == "frame_changed", m
    assert n["mode"] == "full" and n["fallback_reason"] == "exr_requires_full", n
    assert o["mode"] == "rect" and o["changed"] is False, o
    # After all that a whole picture is the same as in a run of its own.
    last = whole("last" + kind, *base, *(x for v in ("green=0.9", "left=-0.6", "lamp=40", "glow=0.3", "line=0.9", "eye=0.4") for x in ("--set", v)))
    patched("l", [0, 0, W, H], last, last)

# Several shutter samples and double detail find one part for all of them.
for more in (("--samples", "3"), ("--trace-detail", "2"), ("--gpu",), ("--transparent",)):
    said = talk(*more, lines=[draw("p"), put(green=0.9), draw("q", object=2), draw("r", rect=[11, 13, 21, 9])])
    old, new = whole("p", *more), whole("q", *more, "--set", "green=0.9")
    patched("p", [0, 0, W, H], old, old)
    patched("q", said[2]["traced_rect"], new, old)
    assert said[2]["mode"] == "object" and said[2]["traced_pct"] < 50, (more, said)
    assert said[3]["mode"] == "rect" and said[3]["traced_rect"] == [11, 13, 21, 9], (more, said)

# No scene, or light that comes from other frames.
said = talk("--set", "flat=1", lines=[draw("s"), draw("t", rect=[0, 0, 8, 8]), draw("u", object=1)])
assert [x.get("fallback_reason") for x in said] == [None, "no_scene3d", "no_scene3d"], said
flat = whole("flat", "--set", "flat=1")
patched("s", [0, 0, W, H], flat, flat)
said = talk("--temporal-merge", "1", lines=[draw("v"), draw("w", rect=[0, 0, 8, 8])])
assert said[1]["fallback_reason"] == "temporal_active", said
assert open(os.path.join(box, "v.png"), "rb").read() == open(os.path.join(box, "w.png"), "rb").read()

class Worker:
    """A film that stays open for a viewer."""

    def __init__(self, name, *args):
        self.out = os.path.join(box, name + ".bgra")
        self.run = subprocess.Popen([run, "--view-worker", f"{W}x{H}", self.out, *args], cwd=box, env=clean, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def say(self, line):
        self.run.stdin.write(line)
        self.run.stdin.flush()

    def ask(self, before="", **request):
        self.say(before + json.dumps(request) + "\n")

    def told(self):
        return json.loads(self.run.stdout.readline())

    def draw(self, **more):
        self.ask(op="render", frame=4, **more)
        said = self.told()
        return said, open(self.out, "rb").read() if said.get("ok") and "cancelled" not in said else None

    def end(self):
        self.ask(op="quit")
        assert self.told() == {"ok": True}
        assert self.run.wait(10) == 0


# Light that builds up in a viewer ends with the picture that one request gives.
for more in ((), ("--set", "plain=1"), ("--gpu",), ("--samples", "3")):
    w = Worker("steps", "--set", "spp=16", *more)
    said, want = w.draw()
    assert said["accum_spp"] == 0 and said["has_3d"], said
    seen, at = [], 0
    for n in (1, 3, 4, 8):
        said, got = w.draw(accum="add" if at else "reset", sample_start=at, spp=n, target_spp=16, interruptible=True)
        at += n
        assert said["accum_spp"] == at, said
        seen.append(got)
    assert len(set(seen)) == 4 and seen[-1] == want, more
    said, got = w.draw()
    assert got == want and said["accum_spp"] == 0, said
    w.ask(op="info")
    said = w.told()
    assert said["progressive"] and said["spp"] == 16, said
    w.end()
w = Worker("flat", "--set", "flat=1")
said, want = w.draw(accum="reset", spp=4)
assert said["accum_spp"] == 0 and not said["has_3d"], said
w.end()

# A space, or the next request, stops a picture that would take minutes. One without
# "interruptible" goes on to its end.
for more in (("--jobs", "1"), ("--set", "plain=1", "--samples", "2")):
    w = Worker("slow", "--set", "spp=1000", *more)
    said, want = w.draw(spp=2)
    began = time.monotonic()
    w.ask(op="render", frame=4, w=1920, h=1080, accum="reset", interruptible=True)
    time.sleep(0.5)
    assert not select.select([w.run.stdout], [], [], 0)[0], "too fast for this test"
    w.say(" ")
    assert w.told() == {"ok": True, "cancelled": True}
    w.ask(op="render", frame=4, w=1920, h=1080, accum="reset", interruptible=True)
    time.sleep(0.3)
    w.ask(op="select", selected_part=1)
    assert [w.told(), w.told()] == [{"ok": True, "cancelled": True}, {"ok": False, "error": "select requires a rendered frame"}]
    assert time.monotonic() - began < 5, (more, time.monotonic() - began)
    said, got = w.draw(spp=2, w=W, h=H)
    assert got == want, more
    w.end()

# The same light in the preview window. Its final picture is the one of a render, and a
# click, another frame or the end of the window stops a picture that takes minutes.
for more in ([], ["plain"]):
    began = time.monotonic()
    done = subprocess.run([run, "window", *more], cwd=box, env=clean, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and "window ok" in done.stdout, (more, done.stdout, done.stderr)
    assert time.monotonic() - began < 15, more
    # The worker turns light into bytes as the window does. PNG files round in another way.
    w = Worker("whole", "--no-dither", "--set", "spp=24", *(["--set", "plain=1"] if more else []))
    w.ask(op="render", frame=0, w=240, h=136)
    assert w.told()["ok"]
    raw = open(w.out, "rb").read()
    w.end()
    seen = png(os.path.join(box, "steps.png"))
    assert raw == b"".join(p[2::-1] + b"\xff" for row in seen for p in row), more
print("session parts ok")
