"""Gives a Velashot project the frames of a scene that is open in Blender.

    Blender --background --factory-startup set.blend --python tools/blender/plates.py -- --session set

The project names the file and the session, and Blender renders the frames that it shows:

    "media": {"back": {"type": "stream_plate", "blend": "set.blend", "session": "set", "frames": 48}}

With --background it answers until it gets Ctrl-C or SIGTERM. In a Blender with a window, run
it as a script: it then answers between two redraws, and Blender waits while a frame renders.
Other programs of the same user reach it through a local socket. When the path of FOLDER is too
long for one, the socket gets a private folder in TMPDIR or /tmp. It opens no network port,
saves no file of yours and leaves the settings of the scene as they were.

It speaks plate.bin-rpc/1, the protocol of packages/medialive. ~/.stream-plate holds the
records of the sessions and the rendered frames. BLOODSHOT_PLATE_RUNTIME_DIR or --folder
names another folder. Frames stay in FOLDER/frames/SESSION until you delete them, and a scene
that has not changed takes them from there. After any edit every frame is rendered again,
also when the edit cannot be seen. Loading the saved file brings its old frames back.

What a project asks for: `samples` 0 and `device` AUTO are what the scene says. The engine and
`film_transparent` are always those of the project. The names in `passes` do not switch passes
on: do that in the view layer, and name its layers with `layer` or `layers` in the project.
"""
import argparse
import contextlib
import hashlib
import json
import os
import re
import secrets
import signal
import socket
import struct
import sys
import tempfile
import time
import traceback

import bpy
from bpy.app.handlers import persistent

PROTOCOL = 6
MOST_BYTES = 4194304
MOST_PATH = 103
FAREST = 1048574
INFO, FRAME, SEQUENCE = 0x0F, 0x10, 0x1A
ENGINES = ("CYCLES", "EEVEE")
DEVICES = ("AUTO", "CPU", "GPU", "OPTIX", "METAL")
FORMATS = ("PNG", "OPEN_EXR", "OPEN_EXR_MULTILAYER")


class Refusal(Exception):
    """What a client is told, with a code of the protocol."""

    def __init__(self, code, message, hint=""):
        super().__init__(message)
        self.code, self.hint = code, hint


# ---- numbers and texts of the protocol ----


def packed(text):
    data = text.encode()
    return struct.pack("<I", len(data)) + data


class Body:
    """Reads the body of a request from front to back."""

    def __init__(self, data):
        self.data, self.at = data, 0

    def take(self, n):
        part = self.data[self.at : self.at + n]
        if len(part) != n:
            raise Refusal("PARSE_ERROR", "truncated request")
        self.at += n
        return part

    def number(self, kind):
        return struct.unpack("<" + kind, self.take(struct.calcsize(kind)))[0]

    def flag(self):
        x = self.number("B")
        if x > 1:
            raise Refusal("PARSE_ERROR", "invalid flag %d" % x)
        return x == 1

    def text(self):
        try:
            return self.take(self.number("I")).decode()
        except UnicodeDecodeError:
            raise Refusal("PARSE_ERROR", "invalid UTF-8") from None

    def maybe(self, read):
        return read() if self.flag() else None

    def many(self, read):
        n = self.number("I")
        if n > 65536:
            raise Refusal("VALIDATION_ERROR", "a list of %d entries is too long" % n)
        return [read() for _ in range(n)]

    def choice(self, words, what):
        i = self.number("B")
        if i >= len(words):
            raise Refusal("VALIDATION_ERROR", "unknown %s %d" % (what, i))
        return words[i]

    def look(self):
        """How frames are drawn, the part that both render calls share."""
        look = {name: self.number("I") for name in ("width", "height", "percentage", "samples")}
        look["engine"] = self.choice(ENGINES, "engine")
        look["device"] = self.choice(DEVICES, "device")
        look["format"] = self.choice(FORMATS, "file format")
        look["clear"] = self.flag()
        look["camera"] = self.maybe(self.text)
        look["scene"] = self.maybe(self.text)
        look["passes"] = self.many(self.text)
        if self.maybe(self.text) is not None:
            raise Refusal("VALIDATION_ERROR", "frames stay in the folder of the session: leave path and output_dir out")
        look["cache"] = self.flag()
        return look

    def end(self):
        if self.at != len(self.data):
            raise Refusal("PARSE_ERROR", "%d bytes too many" % (len(self.data) - self.at))


# ---- the scene ----


def hashed(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def stamp(path):
    try:
        s = os.stat(path)
        return [path, s.st_size, s.st_mtime_ns]
    except OSError:
        return [path, None, None]


class Watch:
    """Knows whether the scene changed. `generation` counts up with every edit and every load."""

    def __init__(self):
        self.generation, self.edits, self.quiet = 1, 0, 0
        self.birth, self.states = secrets.token_hex(8), {}
        handlers = bpy.app.handlers

        @persistent
        def edited(scene, graph=None):
            if not self.quiet and (graph is None or len(graph.updates) > 0):
                self.generation += 1
                self.edits += 1

        @persistent
        def loaded(*_):
            self.generation += 1
            self.settle()

        @persistent
        def saved(*_):
            self.edits = 0

        self.hooks = [(handlers.depsgraph_update_post, edited), (handlers.load_post, loaded), (handlers.save_post, saved)]
        for place, hook in self.hooks:
            place.append(hook)
        self.settle()

    def close(self):
        for place, hook in self.hooks:
            if hook in place:
                place.remove(hook)

    def settle(self):
        """The scene is now what the file says."""
        with self.ours():
            pass
        self.edits = 0

    @contextlib.contextmanager
    def ours(self):
        """What happens in here is not an edit."""
        self.flush()
        self.quiet += 1
        try:
            yield
        finally:
            self.flush()
            self.quiet -= 1

    def flush(self):
        """Blender tells of changes only when it works them out."""
        for scene in bpy.data.scenes:
            for layer in scene.view_layers:
                layer.update()

    def dirty(self):
        return self.edits > 0 or bpy.data.is_dirty

    def state(self):
        """The same for the same picture: the saved file, or the number of the edit."""
        if self.generation not in self.states:
            path = bpy.data.filepath
            if self.dirty() or not path:
                self.states[self.generation] = ["edit", self.birth, self.generation]
            else:
                whole = hashlib.sha256()
                with open(path, "rb") as f:
                    while part := f.read(1 << 20):
                        whole.update(part)
                self.states[self.generation] = ["file", whole.hexdigest()]
        used = sorted(set(bpy.utils.blend_paths(absolute=True, packed=False, local=False)))
        return self.states[self.generation] + [bpy.app.version_string, [stamp(p) for p in used]]


def scene_of(name):
    if name is None:
        return bpy.context.scene
    scene = bpy.data.scenes.get(name)
    if scene is None:
        raise Refusal("NOT_FOUND", "the file has no scene %r" % name, "It has: " + ", ".join(s.name for s in bpy.data.scenes))
    return scene


def camera_of(scene, name):
    if name is None:
        if scene.camera is None:
            raise Refusal("BLENDER_ERROR", "the scene %r has no camera" % scene.name, "Set one, or name one in the project.")
        return scene.camera
    camera = scene.objects.get(name)
    if camera is None or camera.type != "CAMERA":
        there = ", ".join(o.name for o in scene.objects if o.type == "CAMERA")
        raise Refusal("NOT_FOUND", "the scene %r has no camera %r" % (scene.name, name), "It has: " + (there or "none"))
    return camera


class Changed:
    """Settings of the scene for a render, that go back to what they were."""

    def __init__(self):
        self.wanted, self.before = [], []

    def plan(self, thing, name, value):
        # Older versions of Blender lack some of them.
        if hasattr(thing, name):
            self.wanted.append((thing, name, value))

    def apply(self):
        # Setting one can change another, so all are read before the first is set.
        self.before = [(thing, name, getattr(thing, name)) for thing, name, _ in self.wanted]
        for thing, name, value in self.wanted:
            setattr(thing, name, value)

    def undo(self):
        for thing, name, value in self.before:
            # A choice that nobody made yet reads as "" and cannot be set back to it.
            if value != "" or thing.bl_rna.properties[name].type != "ENUM":
                setattr(thing, name, value)


def check_device(look):
    if look["engine"] != "CYCLES" or look["device"] in ("AUTO", "CPU"):
        return
    addon = bpy.context.preferences.addons.get("cycles")
    has = getattr(addon.preferences, "compute_device_type", "NONE") if addon else "NONE"
    if has == "NONE" or look["device"] != "GPU" and has != look["device"]:
        raise Refusal("BLENDER_ERROR", "Cycles has no %s device" % look["device"], "Choose one in Blender under Preferences > System, or leave `device` out.")


def engine_name(scene, engine):
    if engine == "CYCLES":
        names = ("CYCLES",)
    else:
        names = ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT")
    before = scene.render.engine
    for name in names:
        try:
            scene.render.engine = name
        except TypeError:
            continue
        scene.render.engine = before
        return name
    raise Refusal("BLENDER_ERROR", "this Blender has no engine " + engine)


def planned(scene, camera, look):
    render, image = scene.render, scene.render.image_settings
    changed = Changed()
    changed.plan(render, "engine", engine_name(scene, look["engine"]))
    if look["engine"] == "CYCLES":
        if look["samples"]:
            changed.plan(scene.cycles, "samples", look["samples"])
        if look["device"] != "AUTO":
            changed.plan(scene.cycles, "device", "CPU" if look["device"] == "CPU" else "GPU")
    elif look["samples"]:
        changed.plan(scene.eevee, "taa_render_samples", look["samples"])
    changed.plan(scene, "camera", camera)
    changed.plan(render, "resolution_x", look["width"])
    changed.plan(render, "resolution_y", look["height"])
    changed.plan(render, "resolution_percentage", look["percentage"])
    changed.plan(render, "film_transparent", look["clear"])
    changed.plan(render, "use_border", False)
    changed.plan(render, "use_file_extension", False)
    changed.plan(render, "use_overwrite", True)
    changed.plan(render, "use_placeholder", False)
    changed.plan(render, "filepath", render.filepath)
    # The kind of medium decides which formats there are, and the format which depths.
    changed.plan(image, "media_type", "MULTI_LAYER_IMAGE" if look["format"] == "OPEN_EXR_MULTILAYER" else "IMAGE")
    changed.plan(image, "file_format", look["format"])
    changed.plan(image, "color_mode", "RGBA")
    changed.plan(image, "color_depth", "16")
    if look["format"] != "PNG":
        changed.plan(image, "exr_codec", "ZIP")
        # The light of the scene in the primaries of Rec. 709, whatever Blender works in.
        changed.plan(image, "color_management", "OVERRIDE")
        changed.plan(image.linear_colorspace_settings, "name", "Linear Rec.709")
    return changed


# ---- the session ----


def default_folder():
    return os.environ.get("BLOODSHOT_PLATE_RUNTIME_DIR") or os.path.join(os.path.expanduser("~"), ".stream-plate")


def short_folder():
    """A new folder that only this user can open, with a path that is short enough for a socket."""
    for parent in (tempfile.gettempdir(), "/tmp"):
        if len(os.fsencode(os.path.join(parent, "plates-12345678", "s"))) <= MOST_PATH:
            with contextlib.suppress(OSError):
                return tempfile.mkdtemp(prefix="plates-", dir=parent)
    raise SystemExit(
        "plates: the path of a socket has at most %d bytes, and neither the folder of the sessions nor TMPDIR nor /tmp can hold one. "
        "Name a shorter folder with BLOODSHOT_PLATE_RUNTIME_DIR or --folder" % MOST_PATH
    )


class Server:
    def __init__(self, session, folder=None):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", session):
            raise SystemExit("plates: a session has 1 to 64 letters, digits, dots, dashes and underscores")
        self.session, self.stopped = session, False
        self.folder = os.path.realpath(folder or default_folder())
        for name in ("", "sessions", "logs", "frames"):
            os.makedirs(os.path.join(self.folder, name), mode=0o700, exist_ok=True)
        self.record = os.path.join(self.folder, "sessions", session + ".json")
        self.log_file = os.path.join(self.folder, "logs", session + ".log")
        self.token = secrets.token_hex(32)
        self.refuse_second()
        self.path = os.path.join(self.folder, "sessions", session + ".sock")
        self.own_folder = None
        if len(os.fsencode(self.path)) > MOST_PATH:
            self.own_folder = short_folder()
            self.path = os.path.join(self.own_folder, "s")
        elif os.path.exists(self.path):
            os.unlink(self.path)
        self.door = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.door.bind(self.path)
        os.chmod(self.path, 0o600)
        self.door.listen(16)
        self.watch = Watch()
        entry = {"session_id": session, "socket_path": self.path, "token": self.token, "started_at": time.time(), "log_file": self.log_file, "protocol": PROTOCOL}
        # Complete before anybody can see it.
        beside = self.record + ".%d" % os.getpid()
        with open(os.open(beside, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            json.dump(entry, f)
        os.replace(beside, self.record)
        self.log("answers for %s" % (bpy.data.filepath or "a file that was never saved"))

    def refuse_second(self):
        try:
            with open(self.record) as f:
                old = json.load(f)["socket_path"]
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as line:
                line.connect(old)
        except (OSError, ValueError, KeyError, TypeError):
            return
        raise SystemExit("plates: another Blender already answers as session %r" % self.session)

    def close(self):
        self.watch.close()
        self.door.close()
        with contextlib.suppress(OSError):
            with open(self.record) as f:
                ours = json.load(f).get("token") == self.token
            if ours:
                os.unlink(self.record)
        with contextlib.suppress(OSError):
            os.unlink(self.path)
        if self.own_folder:
            with contextlib.suppress(OSError):
                os.rmdir(self.own_folder)
        self.log("stopped")

    def log(self, words):
        with open(self.log_file, "a") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + words + "\n")

    def step(self, wait):
        """Answers one request, if one comes within `wait` seconds. Tells whether one came."""
        self.door.settimeout(wait or 0.001)
        try:
            line, _ = self.door.accept()
        except (socket.timeout, BlockingIOError):
            return False
        with line:
            line.settimeout(10)
            try:
                self.answer(line)
            except OSError as e:
                self.log("lost a client: %s" % e)
        return True

    def read(self, line, n):
        data = b""
        while len(data) < n:
            part = line.recv(n - len(data))
            if not part:
                raise ConnectionError("it left in the middle of a request")
            data += part
        return data

    def answer(self, line):
        head = self.read(line, 16)
        op, flags, zeros, number, size = struct.unpack("<BBHII", head[4:])
        if head[:4] != b"BKU1" or size > MOST_BYTES:
            return
        body = Body(self.read(line, size))

        def say(code, data):
            line.sendall(struct.pack("<BBHII", code, 0, 0, number, len(data)) + data)

        started = time.monotonic()
        try:
            if flags > 1 or zeros:
                raise Refusal("PARSE_ERROR", "unknown flags")
            token = body.text() if flags else ""
            if not secrets.compare_digest(token.encode(), self.token.encode()):
                raise Refusal("AUTH_ERROR", "wrong token", "Another Blender may have taken over the session.")
            calls = {INFO: self.info, FRAME: self.frame, SEQUENCE: self.sequence}
            if op not in calls:
                raise Refusal("UNKNOWN_COMMAND", "unknown operation 0x%02x" % op)
            if body.text() != self.session:
                raise Refusal("SESSION_ERROR", "this is session %r" % self.session)
            reply = calls[op](body, lambda: say(0x81, b""))
            say(op | 0x80, reply)
            if op != INFO:
                self.log("operation 0x%02x took %.2f s" % (op, time.monotonic() - started))
        except Refusal as e:
            self.log("refused: %s: %s" % (e.code, e))
            say(0x80, packed(e.code) + packed(str(e)) + packed(e.hint))
        except OSError:
            raise
        except Exception as e:
            self.log(traceback.format_exc())
            say(0x80, packed("INTERNAL_ERROR") + packed("%s: %s" % (type(e).__name__, e)) + packed("See " + self.log_file))

    def info(self, body, beat):
        wanted = body.flag()
        camera = body.maybe(body.text)
        body.end()
        self.watch.flush()
        scene = bpy.context.scene
        out = packed(self.session) + struct.pack("<IQ", os.getpid(), self.watch.generation)
        out += packed(scene.name) + packed(bpy.data.filepath) + bytes([self.watch.dirty(), wanted])
        if wanted:
            out += packed(hashed([self.watch.state(), scene.name, camera]))
        return out

    def frame(self, body, beat):
        number = body.number("i")
        look = body.look()
        body.end()
        _, rows, _ = self.drawn(look, [number], beat)
        path, cached = rows[number]
        size = struct.pack("<iIIBQQB", number, look["width"], look["height"], FORMATS.index(look["format"]), os.path.getsize(path), self.watch.generation, cached)
        return packed(path) + size

    def sequence(self, body, beat):
        start, end, step = (body.maybe(lambda: body.number("i")) for _ in range(3))
        numbers = body.many(lambda: body.number("i"))
        look = body.look()
        body.end()
        scene = scene_of(look["scene"])
        if not numbers:
            start = scene.frame_start if start is None else start
            end = scene.frame_end if end is None else end
            step = scene.frame_step if step is None else step
            if step < 1 or end < start or (end - start) // step >= 65536:
                raise Refusal("VALIDATION_ERROR", "no such frames: %d to %d by %d" % (start, end, step))
            numbers = list(range(start, end + 1, step))
        digest, rows, fresh = self.drawn(look, numbers, beat)
        out = packed(digest) + struct.pack("<QIII", self.watch.generation, len(rows) - fresh, fresh, len(numbers))
        for n in numbers:
            out += struct.pack("<i", n) + packed(rows[n][0]) + bytes([rows[n][1]])
        if len(out) > MOST_BYTES:
            raise Refusal("VALIDATION_ERROR", "too many frames for one answer")
        return out

    def drawn(self, look, numbers, beat):
        """The digest, {frame: (path, cached)} and how many are fresh."""
        self.watch.flush()
        scene = scene_of(look["scene"])
        camera = camera_of(scene, look["camera"])
        look["width"] = look["width"] or scene.render.resolution_x
        look["height"] = look["height"] or scene.render.resolution_y
        if max(look["width"], look["height"]) > 65536 or min(look["width"], look["height"]) < 4:
            raise Refusal("VALIDATION_ERROR", "a frame has 4 to 65536 pixels a side")
        if not 1 <= look["percentage"] <= 100:
            raise Refusal("VALIDATION_ERROR", "percentage is 1 to 100")
        if max(map(abs, numbers)) > FAREST:
            raise Refusal("VALIDATION_ERROR", "Blender has frames up to %d" % FAREST)
        check_device(look)
        wants = {k: v for k, v in look.items() if k != "cache"}
        digest = hashed([self.watch.state(), scene.name, camera.name, wants])
        folder = os.path.join(self.folder, "frames", self.session, digest[:32])
        os.makedirs(folder, mode=0o700, exist_ok=True)
        ending = ".png" if look["format"] == "PNG" else ".exr"
        rows, missing = {}, []
        for n in dict.fromkeys(numbers):
            path = os.path.join(folder, "%d%s" % (n, ending))
            cached = look["cache"] and os.path.isfile(path)
            rows[n] = (path, cached)
            if not cached:
                missing.append(n)
        if missing:
            with self.watch.ours():
                self.render(scene, camera, look, [(n, rows[n][0]) for n in missing], beat)
        return digest, rows, len(missing)

    def render(self, scene, camera, look, jobs, beat):
        changed, before = planned(scene, camera, look), (scene.frame_current, scene.frame_subframe)
        try:
            changed.apply()
            for n, path in jobs:
                # Also finds out that the client has left, before the time for a frame is spent.
                beat()
                beside = path + ".%d.part" % os.getpid()
                scene.frame_set(n)
                scene.render.filepath = beside
                try:
                    done = bpy.ops.render.render(write_still=True, scene=scene.name)
                except RuntimeError as e:
                    raise Refusal("BLENDER_ERROR", "frame %d: %s" % (n, str(e).strip())) from None
                if "FINISHED" not in done or not os.path.isfile(beside):
                    raise Refusal("BLENDER_ERROR", "Blender wrote no picture for frame %d" % n)
                os.replace(beside, path)
        finally:
            changed.undo()
            scene.frame_set(before[0], subframe=before[1])


def serve(session, folder=None, between=None):
    """Answers until it is stopped. `between(server)` runs after every request and every wait."""
    server = Server(session, folder)
    if not bpy.app.background:
        def tick():
            server.step(0)
            return 0.05

        bpy.app.timers.register(tick, persistent=True)
        return server

    def stop(*_):
        server.stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print("plates: session %s answers for %s" % (session, bpy.data.filepath), flush=True)
    try:
        while not server.stopped:
            server.step(0.2)
            if between:
                between(server)
    finally:
        server.close()
    return server


def main():
    words = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(prog="plates.py", description="Gives a Velashot project the frames of the open scene.")
    usual = os.path.splitext(os.path.basename(bpy.data.filepath))[0] or "blender"
    p.add_argument("--session", default=usual, help="the name that the project uses, by default the name of the file")
    p.add_argument("--folder", help="where records and frames go, ~/.stream-plate by default")
    how = p.parse_args(words)
    serve(how.session, how.folder)


if __name__ == "__main__":
    main()
