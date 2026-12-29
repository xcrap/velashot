"""Plays the stream-plate add-on on a local socket of this test and checks what
packages/medialive sends and what it makes of every answer. No other socket is opened."""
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
import time

stage = os.path.abspath(sys.argv[1])
run = os.path.join(stage, "run")
folder = os.path.join(stage, "rt")
records = os.path.join(folder, "sessions")
shutil.rmtree(folder, ignore_errors=True)
os.makedirs(records)
where = os.path.join(stage, "s")
if len(os.fsencode(where)) > 103:
    # No socket can have a longer path. This stage is in a deep folder.
    own = tempfile.mkdtemp(prefix="plates-", dir="/tmp")
    atexit.register(shutil.rmtree, own, True)
    where = os.path.join(own, "s")


def text(s):
    s = s if isinstance(s, bytes) else s.encode()
    return struct.pack("<I", len(s)) + s


class Reader:
    def __init__(self, data): self.data, self.at = data, 0
    def take(self, form):
        size = struct.calcsize("<" + form)
        x = struct.unpack("<" + form, self.data[self.at:self.at + size])[0]
        self.at += size
        return x
    def text(self):
        n = self.take("I")
        self.at += n
        return self.data[self.at - n:self.at].decode()
    def maybe(self, what):
        return what() if self.take("B") else None


def everything(line, n):
    data = b""
    while len(data) < n:
        part = line.recv(n - len(data))
        assert part, "the client left early"
        data += part
    return data


def record(name="set", **changes):
    r = {"session_id": name, "socket_path": where, "token": "", "started_at": 1.5, "log_file": "/tmp/x.log", "protocol": 6}
    r.update(changes)
    return json.dumps({k: v for k, v in r.items() if v is not ...})


def write(words, name="set"):
    data = words if isinstance(words, bytes) else words.encode()
    open(os.path.join(records, name + ".json"), "wb").write(data)


def call(verb, body=None, session="set", seconds=5, **env):
    p = subprocess.run([run, stage, verb, session, repr(seconds), json.dumps(body or {})], capture_output=True, text=True, timeout=20,
                       env={**os.environ, "BLOODSHOT_PLATE_RUNTIME_DIR": folder, **env})
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def serve(reply, verb, body=None, **more):
    """Answers one call with `reply(id)`: bytes, or a list of them with pauses."""
    if os.path.exists(where):
        os.remove(where)
    door = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    door.bind(where)
    door.listen(1)
    door.settimeout(15)
    heard = {}

    def answer():
        line, _ = door.accept()
        line.settimeout(15)
        with line:
            head = everything(line, 16)
            assert head[:4] == b"BKU1"
            op, flags, reserved, number, size = struct.unpack("<BBHII", head[4:])
            assert reserved == 0 and number
            heard.update(op=op, flags=flags, body=everything(line, size))
            for part in reply(number):
                if part is None:
                    # Until the client gives up.
                    line.recv(1)
                    return
                line.sendall(part)
                time.sleep(0.002)

    t = threading.Thread(target=answer)
    t.start()
    try:
        got = call(verb, body, **more)
    finally:
        t.join()
        door.close()
        os.remove(where)
    return got, heard


def frame(op, number, body=b"", flags=0, reserved=0):
    return struct.pack("<BBHII", op, flags, reserved, number, len(body)) + body


def says(got, code, message, **more):
    assert got["ok"] is False and got["code"] == code, got
    assert got["message"] == message if isinstance(message, str) else message[0] in got["message"], got
    for k, v in more.items():
        assert got.get(k) == v, (k, got)


# ---- good answers ----
write(record())
beat = lambda n: frame(0x81, n)
info = text("set") + struct.pack("<IQ", 4242, 2 ** 64 - 2) + text("Scène") + text("/a/set.blend") + b"\1" + b"\1" + text("abc")
# Heartbeats, and an answer that comes in pieces.
got, heard = serve(lambda n: [beat(n), beat(n) + frame(0x8f, n, info)[:9], frame(0x8f, n, info)[9:30], frame(0x8f, n, info)[30:]], "info", {"want_digest": True, "camera": "Cam é"})
assert list(got.items()) == [("session_id", "set"), ("pid", 4242), ("producer_generation", 2 ** 64 - 2), ("scene", "Scène"), ("filepath", "/a/set.blend"), ("dirty", True), ("sequence_digest", "abc")], got
assert heard == {"op": 0x0f, "flags": 0, "body": text("set") + b"\1\1" + text("Cam é")}, heard
none = text("set") + struct.pack("<IQ", 1, 7) + text("") + text("") + b"\0\0"
got, heard = serve(lambda n: [frame(0x8f, n, none)], "info")
assert got["sequence_digest"] is None and got["dirty"] is False and heard["body"] == text("set") + b"\0\0"


def look(r):
    names = {"width": "I", "height": "I", "percentage": "I", "samples": "I", "engine": "B", "device": "B", "file_format": "B", "film_transparent": "B"}
    out = {k: r.take(f) for k, f in names.items()}
    out["camera"], out["scene"] = r.maybe(r.text), r.maybe(r.text)
    out["passes"] = [r.text() for _ in range(r.take("I"))]
    out["target"], out["use_cache"] = r.maybe(r.text), r.take("B")
    assert r.at == len(r.data)
    return out


usual = {"width": 0, "height": 0, "percentage": 100, "samples": 0, "engine": 0, "device": 0, "file_format": 1, "film_transparent": 0,
         "camera": None, "scene": None, "passes": [], "target": None, "use_cache": 1}
one = text("/r/f.exr") + struct.pack("<iIIBQQB", -3, 1920, 1080, 2, 5_000_000_000, 9, 1)
write(record(token="sécret"))
got, heard = serve(lambda n: [frame(0x90, n, one)], "frame")
assert list(got.items()) == [("path", "/r/f.exr"), ("frame", -3), ("width", 1920), ("height", 1080), ("file_format", "OPEN_EXR_MULTILAYER"), ("bytes", 5_000_000_000), ("producer_generation", 9), ("cached", True)], got
r = Reader(heard["body"])
assert heard["op"] == 0x10 and heard["flags"] == 1 and r.text() == "sécret" and r.text() == "set" and r.take("i") == 0
assert look(r) == usual
own = {"frame": -7, "width": 1280, "height": 720, "percentage": 50, "samples": 64, "engine": "BLENDER_EEVEE", "device": "METAL", "file_format": "PNG",
       "film_transparent": True, "camera": "Cam", "scene": "Scene", "passes": ["beauty", "matte"], "path": "/o.exr", "use_cache": False}
got, heard = serve(lambda n: [frame(0x90, n, one)], "frame", own)
r = Reader(heard["body"])
r.text(), r.text()
assert r.take("i") == -7
assert look(r) == {"width": 1280, "height": 720, "percentage": 50, "samples": 64, "engine": 1, "device": 4, "file_format": 0, "film_transparent": 1,
                   "camera": "Cam", "scene": "Scene", "passes": ["beauty", "matte"], "target": "/o.exr", "use_cache": 0}

write(record())
frames = [(k, "/r/%d.exr" % k, k % 2) for k in range(1, 1501)]
many = text("dig") + struct.pack("<QIII", 3, 750, 750, len(frames)) + b"".join(struct.pack("<i", k) + text(p) + bytes([c]) for k, p, c in frames)
got, heard = serve(lambda n: [frame(0x9a, n, many)], "sequence", {"frames": [5, -6], "step": 2, "output_dir": "/o", "camera": None})
assert list(got) == ["sequence_digest", "producer_generation", "cached_count", "rendered_count", "frames"] and got["cached_count"] == 750
assert got["frames"] == [{"frame": k, "path": p, "cached": bool(c)} for k, p, c in frames]
r = Reader(heard["body"])
assert heard["op"] == 0x1a and r.text() == "set" and [r.maybe(lambda: r.take("i")) for _ in range(3)] == [None, None, 2]
assert [r.take("i") for _ in range(r.take("I"))] == [5, -6]
assert look(r) == dict(usual, target="/o")

# ---- errors of the add-on ----
wrong = lambda *parts: lambda n: [frame(0x80, n, b"".join(text(p) for p in parts))]
got, _ = serve(wrong("BLENDER_ERROR", "no camera", "Add one."), "frame")
says(got, "BLENDER_ERROR", "no camera", fix_hint="Add one.", session="set")
got, _ = serve(wrong("", "odd", ""), "frame")
says(got, "INTERNAL_ERROR", "odd", session="set", fix_hint=None)
got, _ = serve(wrong("TIMEOUT", "", ""), "frame")
says(got, "TIMEOUT", "TIMEOUT")
got, _ = serve(wrong("OOPS", "what", ""), "frame")
says(got, "PROTOCOL_ERROR", "daemon error has an unknown code 'OOPS': what")
got, _ = serve(wrong("", "", ""), "frame")
says(got, "PROTOCOL_ERROR", "daemon sent an empty BKU1 error frame")

# ---- answers that break the protocol ----
bad = {
    "trailing bytes in BKU1 reply (1 left)": lambda n: [frame(0x90, n, one + b"x")],
    "truncated BKU1 reply body": lambda n: [frame(0x90, n, one[:-1])],
    "invalid BKU1 bool byte 2": lambda n: [frame(0x90, n, one[:-1] + b"\2")],
    "invalid BKU1 file_format tag 9": lambda n: [frame(0x90, n, text("") + struct.pack("<iIIBQQB", 0, 1, 1, 9, 0, 0, 0))],
    "invalid UTF-8 in BKU1 reply: 'utf-8' codec can't decode byte 0xff in position 0: invalid start byte": lambda n: [frame(0x90, n, text(b"\xff") + one)],
    "unexpected BKU1 reply opcode 0x8f (expected 0x90)": lambda n: [frame(0x8f, n, none)],
    "BKU1 reply has non-zero flags 1": lambda n: [frame(0x90, n, one, flags=1)],
    "BKU1 reply has non-zero reserved bytes": lambda n: [frame(0x90, n, one, reserved=256)],
    "BKU1 heartbeat frame must be empty": lambda n: [frame(0x81, n, b"x")],
    "daemon frame declares 4194305 bytes, over the 4194304 byte limit": lambda n: [struct.pack("<BBHII", 0x90, 0, 0, n, 4194305)],
    "stream-plate session 'set' closed mid-BKU1 body: got 5 of %d bytes" % len(one): lambda n: [frame(0x90, n, one)[:17]],
    "stream-plate session 'set' closed mid-BKU1 envelope: got 3 of 12 bytes": lambda n: [b"\x90\0\0"],
}
for message, reply in bad.items():
    got, _ = serve(reply, "frame")
    says(got, "PROTOCOL_ERROR", message, session="set")
got, _ = serve(lambda n: [frame(0x90, (n + 1) & 0xffffffff, one)], "frame")
says(got, "PROTOCOL_ERROR", ["daemon answered request "])
got, _ = serve(lambda n: [frame(0x9a, n, text("") + struct.pack("<QIII", 0, 0, 0, 65537))], "sequence")
says(got, "PROTOCOL_ERROR", "BKU1 array count 65537 exceeds limit")
got, _ = serve(lambda n: [frame(0x9a, n, text("") + struct.pack("<QIII", 0, 0, 0, 9))], "sequence")
says(got, "PROTOCOL_ERROR", "truncated BKU1 RenderSequence frames array")

# ---- nobody answers ----
got, _ = serve(lambda n: [], "frame")
says(got, "CONNECTION_ERROR", "stream-plate session 'set' closed the socket without answering", session="set")
began = time.time()
got, _ = serve(lambda n: [beat(n), None], "frame", seconds=0.4)
says(got, "TIMEOUT", "stream-plate session 'set' did not answer before the deadline", session="set")
assert 0.35 < time.time() - began < 5
says(call("info"), "CONNECTION_ERROR", "cannot connect to stream-plate session 'set' at %s: [Errno 2] No such file or directory" % where, session="set")
left = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
left.bind(where)
left.close()
says(call("info"), "CONNECTION_ERROR", "cannot connect to stream-plate session 'set' at %s: [Errno 61] Connection refused" % where)
os.remove(where)
path = os.path.join(records, "gone.json")
says(call("info", session="gone"), "NOT_FOUND", "session 'gone' is not running: no record at " + path, session="gone")

# ---- records ----
path = os.path.join(records, "set.json")
record_of = "session record " + path
for words, message in (
    (record(socket_path=...), " is missing keys: socket_path"),
    (record(token=..., log_file=...), " is missing keys: log_file, token"),
    (record(zebra=1, apple=2), " has unknown keys: apple, zebra"),
    (record(session_id="it's"), " names \"it's\", not 'set'"),
    (record(session_id=[None, True, {"a": 1.5}]), " names [None, True, {'a': 1.5}], not 'set'"),
    (record(socket_path=""), " has no socket path"),
    (record(socket_path="/a\0b"), " has a socket path with a NUL"),
    (record(socket_path="a//b"), " has a relative socket path a/b"),
    (record(token=5), " has a non-string token"),
    (record(started_at="now"), " has a non-finite started_at"),
    (record(log_file=None), " has no log path"),
    (record(last_snapshot_path=3), " has a non-string last_snapshot_path"),
    (record(protocol="6"), " has an invalid protocol"),
    (record(protocol=-1), " has an invalid protocol"),
    ("[]", " is not an object"),
    ('{"token":"","token":""}', " is malformed: duplicate JSON key 'token'"),
    ('{"started_at":NaN}', " is malformed: non-finite JSON number NaN"),
    ('{"started_at":1e999}', " is malformed: outside finite float range"),
    ("{} x", " is malformed: Extra data"),
    (b"\xef\xbb\xbf{}", " is malformed: Unexpected UTF-8 BOM (decode using utf-8-sig): line 1 column 1 (char 0)"),
    (b'{"a\xff":1}', " is malformed: 'utf-8' codec can't decode byte 0xff in position 3: invalid start byte"),
):
    write(words)
    says(call("info"), "PROTOCOL_ERROR", record_of + message, session="set")
write(record(log_file="x" * 65536))
says(call("info"), "PROTOCOL_ERROR", "oversized stream-plate session record")
write(record(protocol=5))
says(call("info"), "INVALID_STATE", "session 'set' runs on wire protocol 5, this client speaks 6; nothing was sent",
     fix_hint="Restart the session's daemon (ba daemon restart --session set).", details={"session": "set", "daemon_protocol": 5, "client_protocol": 6})
write(record(socket_path="/" + "x" * 103))
says(call("info"), "CONNECTION_ERROR", "the socket path /%s is 104 bytes, over the 103-byte local socket path limit" % ("x" * 103))
write(record())
os.chmod(path, 0)
says(call("info"), "CONNECTION_ERROR", "cannot read session record %s: [Errno 13] Permission denied: '%s'" % (path, path))
os.chmod(path, 0o600)
# An older add-on says nothing about its protocol, and the usual folder is in the home folder.
os.makedirs(os.path.join(stage, "home"), exist_ok=True)
shutil.rmtree(os.path.join(stage, "home", ".stream-plate"), ignore_errors=True)
shutil.copytree(folder, os.path.join(stage, "home", ".stream-plate"))
open(os.path.join(stage, "home", ".stream-plate", "sessions", "set.json"), "w").write(record(protocol=...))
says(call("info", HOME=os.path.join(stage, "home"), BLOODSHOT_PLATE_RUNTIME_DIR=""), "CONNECTION_ERROR", ["cannot connect"])

# ---- requests that are never sent ----
for verb, body, message in (
    ("frame", {"width": -1}, "invalid BKU1 width: -1"),
    ("frame", {"samples": 2 ** 32}, "invalid BKU1 samples: 4294967296"),
    ("frame", {"frame": 2 ** 31}, "invalid BKU1 frame: 2147483648"),
    ("frame", {"engine": "WORKBENCH"}, "invalid BKU1 engine: 'WORKBENCH'"),
    ("frame", {"device": "TPU"}, "invalid BKU1 device: 'TPU'"),
    ("frame", {"file_format": "JPEG"}, "invalid BKU1 file_format: 'JPEG'"),
    ("sequence", {"start": 2 ** 40}, "invalid BKU1 start: 1099511627776"),
    ("sequence", {"frames": [0] * 65537}, "BKU1 frames exceeds array bound (65537)"),
):
    got = call(verb, body, session="gone")
    says(got, "VALIDATION_ERROR", message, session=None)
for name, message in (("", "invalid session id: expected a non-empty string"), ("a/b", "invalid session id 'a/b': only ASCII letters, digits, '.', '_' and '-'"),
                      (".a", "invalid session id '.a': must start with an ASCII letter or digit"), ("a" * 65, "invalid session id '%s': longer than 64 bytes" % ("a" * 65))):
    says(call("info", session=name), "VALIDATION_ERROR", message, session=None)
says(call("info", seconds=0), "VALIDATION_ERROR", "invalid timeout: expected a positive finite number of seconds")
print("live sessions ok")
