"""Live plates from tools/blender/plates.py, with the Blender of this Mac when there is one.

Blender runs without a window and with factory settings. It opens only the scene that
tests/blender/scene.py makes in the folder of this test, and keeps all its files there.
Without Blender the same script runs here on a scene that is played, and says so."""
import json, os, shutil, signal, stat, struct, subprocess, sys, tempfile, threading, time, types, zlib

stage = os.path.realpath(sys.argv[1])
here = os.path.dirname(os.path.realpath(__file__))
run = os.path.join(stage, "run")
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
SCENE = os.path.join(here, "blender", "scene.py")
W, H = 64, 36
SKY, SQUARE, BLUE = (0.0625, 0.125, 0.25), (4.0, 0.5, 0.25), (0.25, 0.5, 4.0)


def begin(name, place=None):
    """A new folder for everything that follows. `place` is the one of the sessions."""
    global work, runtime, env, blender_env
    work = os.path.join(stage, name)
    runtime = place or os.path.join(work, "rt")
    shutil.rmtree(work, ignore_errors=True)
    for name in (work, runtime, at("user"), at("tmp")):
        os.makedirs(name, exist_ok=True)
    env = {**os.environ, "BLOODSHOT_PLATE_RUNTIME_DIR": runtime}
    blender_env = {**env, "BLENDER_USER_RESOURCES": os.path.join(work, "user"), "TMPDIR": os.path.join(work, "tmp"), "PYTHONDONTWRITEBYTECODE": "1"}


def at(name):
    return os.path.join(work, name)


def record(session):
    return os.path.join(runtime, "sessions", session + ".json")


def project(name, clips=None, frames=24, media=None, **source):
    source = {"type": "stream_plate", "blend": "set.blend", "session": "set", "frames": frames, **source}
    clips = clips or [{"id": "one", "src": "set", "at": 0, "in": 0, "duration": 4, "track": 0}]
    json.dump({"version": 1, "rate": "24", "size": [W, H], "media": {"set": source, **(media or {})}, "clips": clips}, open(at(name), "w"))


def cli(*args, words=None, code=0):
    p = subprocess.run([run, stage, *args], cwd=work, env=env, input=words, capture_output=True, text=True, timeout=60)
    assert p.returncode == code, (args, p.returncode, p.stdout, p.stderr)
    lines = [json.loads(line) for line in p.stdout.splitlines()]
    return lines if words else lines[0]


def counts(reply, session="set"):
    return reply["stream_renders"].get(session, 0), reply["stream_cached"].get(session, 0)


def exr(name):
    """The pixels of a file that our own writer made: one part with lines of A, B, G and R."""
    data, line = open(at(name), "rb").read(), 8 + 8 * W
    data, out = data[len(data) - H * line :], []
    for y in range(H):
        row = data[y * line : (y + 1) * line]
        assert struct.unpack("<ii", row[:8]) == (y, 8 * W)
        a, b, g, r = (struct.unpack("<%de" % W, row[8 + k * 2 * W : 8 + (k + 1) * 2 * W]) for k in range(4))
        out.append(list(zip(r, g, b, a)))
    return out


def check(name, x, y=H // 2, square=SQUARE, near=0.0):
    """The square of a frame lies around x and y, and everything else is sky."""
    rows = exr(name)
    for i in range(H):
        for j in range(W):
            # Its edge may be softened.
            far = max(abs(j + 0.5 - x), abs(i + 0.5 - y))
            if 5 < far < 7:
                continue
            want = (*(square if far < 6 else SKY), 1.0)
            assert all(abs(u - v) <= near * v for u, v in zip(rows[i][j], want)), (name, j, i, rows[i][j], want)


def middle(frame):
    return W / 2 - 28 + 2 * frame


# ---- what is common to both ----
def everywhere():
    """Verbs that need nothing but a scene that stays as it is, at frame 3."""
    project("still.json", frames=4, frame_origin=3)
    assert cli("validate", "still.json")["frames"] == 4
    first = cli("still", "still.json", "--engine", "linear", "--at", "0", "-o", "s.exr")
    again = cli("still", "still.json", "--engine", "linear", "--at", "0", "-o", "s2.exr")
    assert (counts(first), counts(again)) == ((1, 0), (0, 1)), (first, again)
    check("s.exr", middle(3))
    said = subprocess.run([run, stage, "film", at("set.blend")], cwd=work, env=env, capture_output=True, text=True, timeout=60)
    assert said.returncode == 0, said.stderr
    numbers = [float(x) for x in said.stdout.split()]
    assert numbers == [2 * x for x in SKY + SQUARE] + list(SKY + SQUARE), numbers
    # The errors of the script arrive whole.
    project("nobody.json", camera="Nobody")
    said = cli("still", "nobody.json", "--engine", "linear", "--at", "0", "-o", "no.exr", code=2)
    assert (said["code"], said["message"]) == ("NOT_FOUND", "the scene 'Scene' has no camera 'Nobody'"), said
    assert said["fix_hint"] == "It has: Main, Low" and not os.path.exists(at("no.exr")), said


def gone():
    said = cli("still", "still.json", "--engine", "linear", "--at", "0", "-o", "no.exr", code=2)
    assert said["code"] == "NOT_FOUND" and "session 'set' is not running" in said["message"], said
    assert os.listdir(os.path.join(runtime, "sessions")) == [], "the session left files behind"


# ---- with Blender ----
class Blender:
    def __init__(self, blend, session):
        self.file = "edit-" + session
        self.log = open(at(session + ".txt"), "w")
        words = [BLENDER, "--background", "--factory-startup", at(blend), "--python-exit-code", "3", "--python", SCENE, "--", "serve", session, work]
        self.process = subprocess.Popen(words, cwd=work, env=blender_env, stdout=self.log, stderr=self.log)
        self.wait(lambda: os.path.exists(record(session)))

    def wait(self, ready):
        end = time.monotonic() + 60
        while not ready():
            assert self.process.poll() is None, open(self.log.name).read()[-3000:]
            assert time.monotonic() < end, "Blender does not answer"
            time.sleep(0.02)

    def edit(self, word):
        with open(at("edit.new"), "w") as f:
            f.write(word)
        os.replace(at("edit.new"), at(self.file))
        self.wait(lambda: not os.path.exists(at(self.file)))

    def stop(self):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            self.process.wait(30)
        self.log.close()


def png(name):
    data, i, body = open(at(name), "rb").read(), 8, b""
    w, h, bits, kind = struct.unpack(">IIBB", data[16:26])
    while i < len(data):
        n, what = struct.unpack(">I4s", data[i : i + 8])
        body += data[i + 8 : i + 8 + n] if what == b"IDAT" else b""
        i += 12 + n
    size = {2: 3, 6: 4}[kind] * bits // 8
    raw, rows, last = zlib.decompress(body), [], bytes(w * size)
    for y in range(h):
        way, row = raw[y * (w * size + 1)], bytearray(raw[y * (w * size + 1) + 1 : (y + 1) * (w * size + 1)])
        for k in range(len(row)):
            a, b, c = row[k - size] if k >= size else 0, last[k], last[k - size] if k >= size else 0
            p = a + b - c
            paeth = min((abs(p - a), 0, a), (abs(p - b), 1, b), (abs(p - c), 2, c))[2]
            row[k] = (row[k] + (0, a, b, (a + b) // 2, paeth)[way]) & 255
        rows.append([tuple(row[j * size + k * (bits // 8)] for k in range(3)) for j in range(w)])
        last = row
    return rows


def srgb(v):
    v = min(max(v, 0), 1)
    return 255 * (12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055)


def real():
    begin("blender")
    done = subprocess.run([BLENDER, "--background", "--factory-startup", "--python-exit-code", "3", "--python", SCENE, "--", "make", at("set.blend")], cwd=work, env=blender_env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    before = open(at("set.blend"), "rb").read()
    shutil.copyfile(at("set.blend"), at("other.blend"))
    blender = Blender("set.blend", "set")
    second = None
    try:
        blender.edit("tell")
        settings = open(at("told")).read()
        everywhere()

        # One movie of two sources: the second plays backwards from its picture 5, in another
        # Blender, through the lower camera.
        second = Blender("other.blend", "other")
        clips = [
            {"id": "one", "src": "set", "at": 0, "in": 0, "duration": 8, "track": 0},
            {"id": "two", "src": "low", "at": 8, "in": 5, "duration": 4, "speed": "-1", "audio": False, "track": 0},
        ]
        low = {"type": "stream_plate", "blend": "other.blend", "session": "other", "camera": "Low", "frames": 24}
        project("live.json", clips, media={"low": low})
        made = cli("render", "live.json", "--engine", "linear", "--codec", "exr", "-o", "frames")
        # The frames 3 and 1 to 6 are there from before.
        assert made["frames"] == 12 and sum(counts(made)) == 8 and counts(made, "other") == (4, 0), made
        for n in range(8):
            check("frames/frame-%010d.exr" % n, middle(1 + n))
        for n in range(8, 12):
            check("frames/frame-%010d.exr" % n, middle(1 + 13 - n), H / 2 - 10)
        for engine, codec, out in (("linear", "prores", "l.mov"), ("metal", "h264", "m.mp4")):
            film = cli("render", "live.json", "--engine", engine, "--codec", codec, "-o", out)
            assert film["frames"] == 12 and counts(film) == (0, 8) and counts(film, "other") == (0, 4), film
            shown = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", at(out)], capture_output=True, text=True, check=True)
            assert shown.stdout.strip().strip(",") == "12", shown.stdout
        cli("still", "live.json", "--at", "9", "-o", "m.png")
        rows = png("m.png")
        for x, y, color in ((60, 30, SKY), (int(middle(5)), 8, SQUARE)):
            assert all(abs(u - srgb(v)) <= 1.5 for u, v in zip(rows[y][x], color)), (rows[y][x], color)

        # A preview that stays open sees every edit, and the old frames once the file is loaded again.
        for engine in ("linear", "metal"):
            talk = subprocess.Popen([run, stage, "preview", "still.json", "--engine", engine], cwd=work, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

            def ask(name):
                talk.stdin.write('{"at":0,"out":"%s-%s.png"}\n' % (engine, name))
                talk.stdin.flush()
                said = json.loads(talk.stdout.readline())
                assert said["ok"], said
                return png("%s-%s.png" % (engine, name))[H // 2][int(middle(3))]

            first, same = ask("one"), ask("two")
            blender.edit("blue")
            after = ask("blue")
            blender.edit("reload")
            assert first == same == ask("back") and first[0] > 250 > after[0] and after[2] > 250, (first, after)
            talk.stdin.close()
            assert talk.wait(30) == 0
        project("eevee.json", engine="EEVEE", samples=2)
        cli("still", "eevee.json", "--engine", "linear", "--at", "2", "-o", "e.exr")
        check("e.exr", middle(3), near=0.002)
        blender.edit("blue")
        said = cli("still", "still.json", "--engine", "linear", "--at", "0", "-o", "blue.exr")
        assert counts(said) == (1, 0), said
        check("blue.exr", middle(3), square=BLUE)
        said = cli("freeze", "still.json", "-o", "take", code=2)
        assert said["message"] == "stream-plate session 'set' has unsaved edits; save it or pass --allow-dirty", said
        blender.edit("reload")
        said = cli("still", "still.json", "--engine", "linear", "--at", "0", "-o", "back.exr")
        assert counts(said) == (0, 1), said
        check("back.exr", middle(3))

        # A frozen take needs no Blender.
        said = cli("freeze", "still.json", "-o", "take")["takes"]["set"]
        assert (said["frames"], said["available"], said["rendered"], said["cached"]) == (4, [3, 7], 0, 4), said
        cli("import-take", said["take"], "-o", "frozen.json", "--engine", "linear")
        cli("still", "frozen.json", "--engine", "linear", "--at", "2", "-o", "frozen.exr")
        check("frozen.exr", middle(5))

        # Files with a part for every pass, as Blender 5 writes them.
        project("combined.json", file_format="OPEN_EXR_MULTILAYER", layer="ViewLayer.Combined")
        cli("still", "combined.json", "--engine", "linear", "--at", "2", "-o", "c.exr")
        check("c.exr", middle(3))
        project("depth.json", layer="ViewLayer.Depth")
        # Blender puts the sky 10,000,000,000 away, more than a 16-bit canvas can hold.
        said = cli("still", "depth.json", "--engine", "linear", "--at", "2", "-o", "d.exr", code=2)
        assert said["message"] == "linear plate contains nonfinite pixels or invalid alpha", said
        blender.edit("shadow")
        project("shadow.json", [{"id": "sky", "src": "sky", "at": 0, "in": 0, "duration": 4, "track": 0}, {"id": "one", "src": "set", "at": 0, "in": 0, "duration": 4, "track": 1}], media={"sky": "back.exr"}, scene="Shadow", film_transparent=True, passes=["shadow_mult"], layers={"shadow_mult": "ViewLayer.Shadow Catcher"})
        cli("still", "shadow.json", "--engine", "linear", "--at", "0", "-o", "shadow.exr")
        rows = exr("shadow.exr")
        dark, lit = rows[H // 2][W // 2], rows[4][W // 2]
        # The screen throws a little light back, so its shadow is not black.
        assert all(u < 0.3 * v for u, v in zip(dark, SKY)) and all(abs(u - v) < 0.1 * v for u, v in zip(lit, SKY)), (dark, lit)
        blender.edit("scene")

        # Nothing of the scene or its file is different after all this.
        blender.edit("tell")
        assert open(at("told")).read() == settings, "the settings of the scene changed"
        assert open(at("set.blend"), "rb").read() == before
        assert not [name for _, _, names in os.walk(os.path.join(runtime, "frames")) for name in names if name.endswith(".part")]
    finally:
        blender.stop()
        if second:
            second.stop()
    gone()
    version = subprocess.run([BLENDER, "--version"], env=blender_env, capture_output=True, text=True, timeout=60).stdout.split("\n")[0]
    return "with " + version


# ---- without Blender ----
def played():
    """The server of tools/blender/plates.py on a scene that has only what it asks for, with a
    folder that has room for its socket and with one whose path is too long."""
    begin("played")
    camera = lambda name: types.SimpleNamespace(name=name, type="CAMERA")
    things = {"Main": camera("Main"), "Low": camera("Low")}

    class Named(dict):
        """What Blender has for a list with names."""

        def __iter__(self):
            return iter(self.values())

    size = types.SimpleNamespace(resolution_x=W, resolution_y=H)
    scene = types.SimpleNamespace(name="Scene", camera=things["Main"], objects=Named(things), render=size, view_layers=[], frame_start=1, frame_end=24, frame_step=1)

    handlers = types.ModuleType("bpy.app.handlers")
    handlers.depsgraph_update_post, handlers.load_post, handlers.save_post = [], [], []
    handlers.persistent = lambda f: f
    bpy = types.ModuleType("bpy")
    bpy.app = types.ModuleType("bpy.app")
    bpy.app.handlers, bpy.app.background, bpy.app.version_string = handlers, True, "0"
    bpy.data = types.SimpleNamespace(scenes=Named(Scene=scene), filepath=at("set.blend"), is_dirty=False)
    bpy.context = types.SimpleNamespace(scene=scene)
    bpy.utils = types.SimpleNamespace(blend_paths=lambda **_: [])
    sys.modules.update({"bpy": bpy, "bpy.app": bpy.app, "bpy.app.handlers": handlers})
    sys.dont_write_bytecode = True
    sys.path.insert(0, os.path.join(here, "..", "tools", "blender"))
    import plates

    short = tempfile.mkdtemp(prefix="rt-", dir="/tmp")
    try:
        assert len(os.path.join(short, "sessions", "set.sock")) <= plates.MOST_PATH, short
        place = served(plates, handlers, scene, short)
        assert place == os.path.join(os.path.realpath(short), "sessions", "set.sock"), place
    finally:
        shutil.rmtree(short)
    place = served(plates, handlers, scene, os.path.join(work, "long" * 25, "rt"))
    assert len(place) <= plates.MOST_PATH and not place.startswith(stage), place
    assert not os.path.exists(os.path.dirname(place)), "the private folder of the socket is still there"

    # No folder is short enough: the message says what to do, and nothing is left.
    limit, plates.MOST_PATH = plates.MOST_PATH, 12
    try:
        plates.Server("set", runtime)
        raise AssertionError("a socket path of any length was accepted")
    except SystemExit as e:
        assert "at most 12 bytes" in str(e) and "BLOODSHOT_PLATE_RUNTIME_DIR" in str(e), e
    finally:
        plates.MOST_PATH = limit
    assert os.listdir(os.path.join(runtime, "sessions")) == []
    return "WITHOUT BLENDER: only the script and the protocol were tried, on a scene that is played"


def served(plates, handlers, scene, place):
    """Every verb with the sessions in the folder `place`. Gives the path of the socket."""
    begin("played", place)
    open(at("set.blend"), "w").write("not a scene")

    class Played(plates.Server):
        def render(self, scene, camera, look, jobs, beat):
            assert (look["engine"], look["format"], look["width"], look["height"]) == ("CYCLES", "OPEN_EXR", W, H), look
            for n, path in jobs:
                beat()
                shutil.copyfile(os.path.join(stage, "frame.exr"), path)

    server = Played("set", place)
    path = json.load(open(record("set")))["socket_path"]
    modes = [stat.S_IMODE(os.stat(name).st_mode) for name in (path, os.path.dirname(path))]
    assert path == server.path and modes == [0o600, 0o700], (path, modes)
    over = threading.Event()

    def loop():
        while not over.is_set():
            server.step(0.1)

    t = threading.Thread(target=loop)
    t.start()
    try:
        everywhere()
        # An edit gives a new state, and the frames of the old one are not used for it.
        for hook in handlers.depsgraph_update_post:
            hook(scene)
        said = cli("still", "still.json", "--engine", "linear", "--at", "0", "-o", "s3.exr")
        assert counts(said) == (1, 0), said
        said = cli("freeze", "still.json", "-o", "take", code=2)
        assert "has unsaved edits" in said["message"], said
        for hook in handlers.load_post:
            hook()
        assert counts(cli("still", "still.json", "--engine", "linear", "--at", "0", "-o", "s4.exr")) == (0, 1)
        # A client without the token learns nothing.
        token, server.token = server.token, "other"
        said = cli("still", "still.json", "--engine", "linear", "--at", "0", "-o", "no.exr", code=2)
        assert (said["code"], said["message"]) == ("AUTH_ERROR", "wrong token"), said
        server.token = token
    finally:
        over.set()
        t.join()
        server.close()
    gone()
    return path


# The part without Blender runs everywhere, so that it is also tried here.
said = played()
if os.path.exists(BLENDER):
    said = real()
print("ok, " + said)
