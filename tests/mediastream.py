"""Plays the stream-plate add-on for films that draw a live stream. The only socket is the
one that this test makes."""
import atexit
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading

stage = os.path.abspath(sys.argv[1])
run = os.path.join(stage, "run")
folder = os.path.join(stage, "rt")
where = os.path.join(stage, "s")
if len(os.fsencode(where)) > 103:
    # No socket can have a longer path. This stage is in a deep folder.
    own = tempfile.mkdtemp(prefix="plates-", dir="/tmp")
    atexit.register(shutil.rmtree, own, True)
    where = os.path.join(own, "s")
shutil.rmtree(folder, ignore_errors=True)
os.makedirs(os.path.join(folder, "sessions"))
if os.path.exists(where):
    os.remove(where)
json.dump({"session_id": "set", "socket_path": where, "token": "key", "started_at": 1, "log_file": "/x", "protocol": 6},
          open(os.path.join(folder, "sessions", "set.json"), "w"))
exr = [os.path.join(stage, "live_%d.exr" % i) for i in range(3)]
assert all(os.path.exists(p) for p in exr), os.listdir(stage)
blend = os.path.join(stage, "set.blend")
open(blend, "w").close()
link = os.path.join(stage, "link.blend")
if os.path.lexists(link):
    os.remove(link)
os.symlink(blend, link)


def text(s): return struct.pack("<I", len(s.encode())) + s.encode()


class Addon:
    """Answers every connection until it is told to stop. `scene` and `generation` are
    what it says it has open, and `asked` is what it heard."""
    def __init__(self, scene="Scene", moves=False, omit=False):
        self.scene, self.moves, self.omit, self.generation, self.asked = scene, moves, omit, 2 ** 63 + 5, []

    def everything(self, line, n):
        data = b""
        while len(data) < n:
            data += line.recv(n - len(data)) or sys.exit("the client left early")
        return data

    def serve(self):
        while True:
            line, _ = self.door.accept()
            with line:
                line.settimeout(15)
                first = line.recv(16)
                if not first:
                    return
                head = first + self.everything(line, 16 - len(first))
                op, flags, _, number, size = struct.unpack("<BBHII", head[4:])
                body = self.everything(line, size)
                assert flags == 1 and body.startswith(text("key") + text("set"))
                body = body[len(text("key") + text("set")):]
                if op == 0x0f:
                    self.asked.append("info")
                    out = text("set") + struct.pack("<IQ", 77, self.generation) + text(self.scene) + text(blend) + b"\0\0"
                else:
                    assert op == 0x1a and body[:3] == b"\0\0\0"
                    n = struct.unpack_from("<I", body, 3)[0]
                    frames = struct.unpack_from("<%di" % n, body, 7)
                    w, h, percent, samples, engine, device, form, clear = struct.unpack_from("<IIIIBBBB", body, 7 + 4 * n)
                    rest = body[7 + 4 * n + 20:]
                    self.asked.append((list(frames), w, h, percent, samples, engine, device, form, clear, rest))
                    if self.moves:
                        self.generation += 1
                    # In another order than asked, as the add-on may.
                    known = [f for f in reversed(frames) if not (self.omit and f == frames[-1])]
                    out = text("dig") + struct.pack("<QIII", self.generation, 1, n - 1, len(known))
                    out += b"".join(struct.pack("<i", f) + text(exr[f - 5]) + b"\1" for f in known)
                line.sendall(struct.pack("<BBHII", 0x81, 0, 0, number, 0) + struct.pack("<BBHII", op | 0x80, 0, 0, number, len(out)) + out)

    def film(self, verb, settings, **env):
        self.door = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.door.bind(where)
        self.door.listen(4)
        t = threading.Thread(target=self.serve)
        t.start()
        try:
            return film(verb, settings, **env)
        finally:
            # An empty connection ends the server.
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as end:
                end.connect(where)
            t.join()
            self.door.close()
            os.remove(where)


def film(verb, settings, **env):
    return subprocess.run([run, stage, verb, json.dumps(settings)], capture_output=True, text=True, timeout=20,
                          env={**os.environ, "BLOODSHOT_PLATE_RUNTIME_DIR": folder, **env})


# Two draws of the same picture render it once, and each asks for the state of the scene.
a = Addon()
p = a.film("draw", {"blend": link, "samples": 32, "engine": "EEVEE", "camera": "Cam"})
assert p.returncode == 0 and p.stdout.split() == ["50", "100", "50", "75"], (p.stdout, p.stderr)
passes = struct.pack("<I", 1) + text("beauty")
look = (8, 4, 100, 32, 1, 0, 1, 0, b"\1" + text("Cam") + b"\1" + text("Scene") + passes + b"\0\1")
assert a.asked == ["info", ([6],) + look, "info", "info", "info", ([7],) + look], a.asked

# Every frame at once.
a = Addon(scene="Set")
p = a.film("all", {"scene": "Set", "width": 1920, "passes": ["a", "b"], "file_format": "OPEN_EXR_MULTILAYER"}, BLOODSHOT_PLATE_TRACE="1")
assert p.returncode == 0 and p.stdout.split() == ["25", "50", "75"], (p.stdout, p.stderr)
assert p.stderr == "stream-plate set rendered=2 cached=1 digest=dig\n", p.stderr
passes = struct.pack("<I", 2) + text("a") + text("b")
assert a.asked == ["info", ([5, 6, 7], 1920, 4, 100, 0, 0, 0, 2, 0, b"\0\1" + text("Set") + passes + b"\0\1")], a.asked

for addon, settings, message in (
    (Addon(scene="Other"), {}, "stream-plate session 'set' has wrong blend or scene"),
    (Addon(), {"blend": "/no/such.blend"}, "stream-plate session 'set' has wrong blend or scene"),
    (Addon(moves=True), {}, "stream-plate session 'set' changed while rendering"),
    (Addon(omit=True), {}, "stream-plate RenderSequence omitted frame 7"),
):
    p = addon.film("all", settings)
    assert p.returncode != 0 and message in p.stderr, (message, p.stdout, p.stderr)
for verb in ("draw", "all"):
    p = film(verb, {})
    assert p.returncode != 0 and "cannot connect to stream-plate session 'set'" in p.stderr, p.stderr
os.remove(os.path.join(folder, "sessions", "set.json"))
p = film("draw", {})
assert p.returncode != 0 and "session 'set' is not running: no record at" in p.stderr, p.stderr
print("live streams ok")
