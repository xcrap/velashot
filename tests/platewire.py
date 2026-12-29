"""Plays the stream-plate add-on on a local socket and lets the program freeze and play a live
source through it. No other socket is opened, and no Blender is needed."""
import atexit, hashlib, json, os, shutil, socket, struct, subprocess, sys, tempfile, threading
stage = os.path.realpath(sys.argv[1])
run = os.path.join(stage, "run")
folder = os.path.join(stage, "wire")
records = os.path.join(stage, "rt", "sessions")
shutil.rmtree(os.path.join(stage, "rt"), ignore_errors=True)
os.makedirs(records)
where = os.path.join(stage, "s")
if len(os.fsencode(where)) > 103:
    # No socket can have a longer path. This stage is in a deep folder.
    own = tempfile.mkdtemp(prefix="plates-", dir="/tmp")
    atexit.register(shutil.rmtree, own, True)
    where = os.path.join(own, "s")
FRAMES = range(7, 10)


def text(s):
    s = s.encode()
    return struct.pack("<I", len(s)) + s


def everything(line, n):
    data = b""
    while len(data) < n:
        part = line.recv(n - len(data))
        assert part, "the client left early"
        data += part
    return data


def info(generation=5, dirty=0):
    return 0x8f, text("set") + struct.pack("<IQ", 71, generation) + text("Scene") + text(os.path.join(folder, "set.blend")) + bytes([dirty]) + b"\1" + text("abc")


def sequence(generation=5):
    rows = b"".join(struct.pack("<i", n) + text(os.path.join(folder, "cache_%d.exr" % n)) + b"\0" for n in FRAMES)
    return 0x9a, text("digest") + struct.pack("<QIII", generation, 0, len(FRAMES), len(FRAMES)) + rows


def frame(n):
    path = os.path.join(folder, "cache_%d.exr" % n)
    return 0x90, text(path) + struct.pack("<iIIBQQB", n, 32, 18, 1, os.path.getsize(path), 5, 0)


def serve(word, answer):
    """Runs the program while `answer(operation, body)` serves its calls. Gives what it says and the operations."""
    if os.path.exists(where):
        os.remove(where)
    json.dump({"session_id": "set", "socket_path": where, "token": "", "started_at": 1.5, "log_file": "/tmp/x.log", "protocol": 6}, open(os.path.join(records, "set.json"), "w"))
    door = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    door.bind(where)
    door.listen(4)
    door.settimeout(0.1)
    heard, wrong = [], []
    over = threading.Event()

    def loop():
        while not over.is_set():
            try:
                line, _ = door.accept()
            except socket.timeout:
                continue
            try:
                with line:
                    line.settimeout(15)
                    head = everything(line, 16)
                    op, _, _, number, size = struct.unpack("<BBHII", head[4:])
                    heard.append(op)
                    code, body = answer(op, everything(line, size))
                    line.sendall(struct.pack("<BBHII", code, 0, 0, number, len(body)) + body)
            except Exception as e:
                wrong.append(repr(e))

    t = threading.Thread(target=loop)
    t.start()
    try:
        p = subprocess.run([run, stage, word], cwd=stage, capture_output=True, text=True, timeout=30, env={**os.environ, "BLOODSHOT_PLATE_RUNTIME_DIR": os.path.join(stage, "rt")})
    finally:
        over.set()
        t.join()
        door.close()
        os.remove(where)
    assert not wrong, wrong
    assert p.returncode == 0, p.stderr
    return p.stdout.strip(), heard


for name in ("cut", "stale", "dirty"):
    shutil.rmtree(os.path.join(folder, name), ignore_errors=True)
said, heard = serve("cut", lambda op, body: info() if op == 0x0f else sequence())
reply = json.loads(said)
assert reply["ok"], reply
assert heard == [0x0f, 0x1a], heard
take = reply["takes"]["back"]
assert (take["frames"], take["available"], take["rendered"], take["cached"], take["sequence_digest"]) == (3, [7, 10], 3, 0, "digest"), take
manifest = json.load(open(os.path.join(folder, "cut", "back", "plates", "manifest.json")))
for n in FRAMES:
    data = open(os.path.join(folder, "cache_%d.exr" % n), "rb").read()
    assert manifest["sha256"]["frame_%04d.exr" % n] == hashlib.sha256(data).hexdigest(), n

# Blender rendered an edited scene, or has edits that are not saved.
said, _ = serve("stale", lambda op, body: info() if op == 0x0f else sequence(6))
assert "session changed while freezing; retry" in said, said
said, heard = serve("dirty", lambda op, body: info(dirty=1))
assert "has unsaved edits; save it or pass --allow-dirty" in said and heard == [0x0f], said


def one(op, body):
    if op == 0x0f:
        return info()
    # The session, then the number of the frame.
    size, = struct.unpack_from("<I", body)
    n, = struct.unpack_from("<i", body, 4 + size)
    return frame(n)


said, heard = serve("play", one)
assert [float(x) for x in said.split()] == [8 / 8, 9 / 8], said
assert heard.count(0x10) == 2, heard
# The add-on refuses.
said, _ = serve("play", lambda op, body: info() if op == 0x0f else (0x80, text("BLENDER_ERROR") + text("no camera") + text("Add one.")))
assert "no camera" in said, said
print("ok")
