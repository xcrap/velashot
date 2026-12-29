# A script steers a viewer that has no window on the screen: it opens, plays, jumps, sets a
# parameter, takes a picture, asks what is selected, and closes.
import json, os, stat, struct, subprocess, sys, time, zlib

stage = os.path.realpath(sys.argv[1])
def path(name): return os.path.join(stage, name)

# The first rows of a picture, which is enough here and takes no time.
def pixels(name, height=64):
    data = open(path(name), "rb").read()
    at, raw = 8, b""
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        if kind == b"IHDR": width, _, _, color = struct.unpack(">IIBB", data[at + 8:at + 18])
        if kind == b"IDAT": raw += data[at + 8:at + 8 + size]
        at += size + 12
    raw, n, last, rows = zlib.decompress(raw), {2: 3, 6: 4}[color], None, []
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
    return lambda x, y: tuple(rows[y][x * n:x * n + 3])

def close(got, want, off=3): return max(abs(a - b) for a, b in zip(got, want)) <= off

# A project with one film that builds and one that does not.
root = path("project")
os.makedirs(os.path.join(root, ".build", "view"))
os.makedirs(os.path.join(root, "packages", "film"))
open(os.path.join(root, "packages", "film", "film.vel"), "w").close()
open(os.path.join(root, "tint.vel"), "w").write("// Tint. One flat color.\nimport film\n")
open(os.path.join(root, "broken.vel"), "w").write("// Broken.\n")
launcher = os.path.join(root, "velashot")
open(launcher, "w").write(f"""#!/bin/sh
root=$(cd "$(dirname "$0")" && pwd)
case "$1" in
    films) echo tint; echo broken ;;
    build) echo "$2" >> "$root/built"
        [ "$2" = tint ] || {{ echo "$2.vel:1:1 a mistake"; exit 1; }}
        printf '#!/bin/sh\\nexec "{path("run")}" "$@"\\n' > "$root/.build/$2"; chmod +x "$root/.build/$2" ;;
esac
""")
os.chmod(launcher, os.stat(launcher).st_mode | stat.S_IXUSR)

# Somebody else's `curl`, which keeps the letter and opens no connection.
os.makedirs(path("bin"))
open(path("bin/curl"), "w").write(f"""#!/bin/sh
printf '%s\\n' "$@" > "{path("curl.args")}"
for a in "$@"; do case "$a" in @*) cat "${{a#@}}" > "{path("letter.json")}" ;; esac; done
printf '{{"id":7}}\\n200'
""")
os.chmod(path("bin/curl"), 0o755)
env = dict(os.environ, PATH=path("bin") + ":" + os.environ["PATH"])
env.pop("VELASHOT_VIEWER_DIR", None)

def steer(*args, code=0):
    done = subprocess.run([path("run"), "--client", root, *args], capture_output=True, text=True, timeout=30, cwd=stage, env=env)
    assert done.returncode == code, (args, done.returncode, done.stdout, done.stderr)
    return json.loads(done.stdout) if done.stdout else done.stderr

def state(): return steer("state")["state"]

def until(what, test):
    end = time.time() + 15
    while time.time() < end:
        s = state()
        if test(s): return s
        time.sleep(0.02)
    raise AssertionError((what, s))

# No viewer yet.
assert "timed out" in steer("ping", "--timeout", "0.1", code=1)["error"]

log = open(path("viewer.log"), "w")
viewer = subprocess.Popen([path("run"), "--root", root, "--headless", "--size", "320x180", "--jobs", "2"], stdout=log, stderr=log, cwd=stage, env=env)
try:
    assert steer("ping") == {"ok": True, "pong": True, "pid": viewer.pid}
    folder = os.path.join(root, ".build", "view", "control")
    assert stat.S_IMODE(os.stat(folder).st_mode) == 0o700, oct(os.stat(folder).st_mode)
    # A second one shows its films but does not listen.
    second = subprocess.run([path("run"), "--root", root, "--headless", "--control-dir", folder], capture_output=True, text=True, timeout=30, cwd=stage)
    assert second.returncode == 1 and "another viewer listens to" in second.stderr, second

    # The first film is not built yet, and it is there a moment later.
    s = until("the film", lambda s: s["build_status"] == "ready")
    assert s["item"]["target"] == "tint" and s["item"]["subtitle"] == "Tint. One flat color." and s["total_frames"] == 30 and s["fps"] == 30 and not s["playing"], s
    assert s["parameters"] == [{"name": "green", "value": 0.5}, {"name": "ink", "value": "#000000"}], s
    assert s["library_len"] == 2 and s["playlist_len"] == 0 and s["active_index"] == 0, s

    # Jump, and take a picture of the whole window.
    assert steer("frame", "20") == {"ok": True}
    shot = steer("screenshot", "frame.png")
    assert shot == {"ok": True, "path": path("frame.png"), "settled": True}, shot
    at = pixels("frame.png")
    assert close(at(464 + 960, 60), (188, 188, 0)), at(464 + 960, 60)
    assert steer("frame", "500") == {"ok": True} and state()["frame"] == 29

    # A parameter, all of them back, and mistakes.
    steer("set", "green=1", "ink=#0000ff")
    steer("frame", "0")
    steer("screenshot", "green.png")
    assert close(pixels("green.png")(464 + 960, 60), (0, 255, 255))
    assert [k["value"] for k in state()["parameters"]] == [1, "#0000ff"]
    assert "must be between 0 and 1" in steer("set", "green=2", code=1)["error"]
    assert "no parameter 'red'" in steer("set", "red=1", code=1)["error"]
    steer("set", "--reset")
    assert [k["value"] for k in state()["parameters"]] == [0.5, "#000000"]

    # Play and pause.
    steer("play")
    a = until("it plays", lambda s: s["playing"] and s["frame"] > 0)
    steer("pause")
    b = state()
    time.sleep(0.2)
    assert not b["playing"] and state()["frame"] == b["frame"]

    # Words, pins and the sides of the window.
    steer("caption", "Take 2", "--subtitle", "warmer")
    steer("pin", "0.25", "0.5", "--note", "Too dark")
    steer("sidebar", "off")
    steer("inspect", "off")
    s = state()
    assert (s["caption"], s["subtitle"], s["sidebar_open"], s["inspect"]) == ("Take 2", "warmer", False, False), s
    assert steer("annotations")["annotations"] == {"pins": [{"id": 1, "u": 0.25, "v": 0.5, "label": "Too dark"}], "strokes": [], "note": "Too dark"}
    steer("clear-annotations")
    assert steer("annotations")["annotations"]["pins"] == []
    steer("caption", "")
    steer("caption", "--subtitle", "")
    steer("screenshot", "plain.png")
    steer("caption", "A few words")
    steer("screenshot", "words.png")
    assert open(path("plain.png"), "rb").read() != open(path("words.png"), "rb").read(), "the caption is not in the window"
    steer("sidebar", "on")
    steer("inspect", "on")

    # Reload builds again and keeps the frame and the parameter.
    steer("frame", "7")
    steer("set", "green=0.75", "ink=#123456")
    os.remove(os.path.join(root, "built"))
    assert steer("reload") == {"ok": True, "build_status": "building"}
    s = until("the film again", lambda s: s["build_status"] == "ready" and os.path.exists(os.path.join(root, "built")))
    assert s["frame"] == 7 and [k["value"] for k in s["parameters"]] == [0.75, "#123456"], s
    assert open(os.path.join(root, "built")).read() == "tint\n"

    steer("set", "--reset")
    assert [k["value"] for k in state()["parameters"]] == [0.5, "#000000"], "the film's own values, also after a build"

    # A 3D file: turn, and ask what is at a place.
    assert steer("open", "box.glb", "--yaw", "30", "--caption", "A box") == {"ok": True, "index": 0}
    s = until("the box", lambda s: s["build_status"] == "ready" and s["settled"])
    assert s["has_3d"] and s["caption"] == "A box" and s["orbit"]["yaw"] == 30 and s["playlist_len"] == 1, s
    steer("camera", "--yaw", "-10", "--distance", "0.8")
    until("it turned", lambda s: s["settled"] and s["orbit"]["yaw"] == -10 and s["orbit"]["distance"] == 0.8)
    steer("highlight", "--u", "0.5", "--v", "0.5")
    part = steer("annotations")["selected_part"]
    assert part and part["albedo"][0] > 0.5 and part["albedo"][1] < 0.1 and part["distance"] > 0, part
    steer("highlight", "--clear")
    assert steer("annotations")["selected_part"] is None

    # Two pictures, from the folder of the script.
    steer("compare", "plain.png", "words.png", "--mode", "side_by_side", "--label-a", "Before", "--label-b", "After")
    s = until("the pair", lambda s: s["item"]["kind"] == "compare" and s["settled"])
    assert s["mode"] == "side_by_side" and s["item"]["target_b"] == path("words.png"), s
    steer("mode", "single")
    assert steer("screenshot", "one.png")["settled"]
    steer("mode", "split", "--split-pos", "0.25")
    steer("blind", "on")
    s = state()
    assert s["mode"] == "split" and s["split_pos"] == 0.25 and s["blind_mode"], s

    # What cannot be shown says why, and the viewer goes on.
    steer("open", "nothing.png")
    s = until("the error", lambda s: s["build_status"] == "error")
    assert "file not found" in s["build_detail"], s
    steer("open", "broken")
    s = until("the mistake", lambda s: s["build_status"] == "error" and "a mistake" in s["build_detail"])
    steer("compare", "plain.png", "nothing.png")
    until("half a pair", lambda s: s["build_status"] == "error" and "file not found" in s["build_detail"])

    # A list of its own, an empty window, and full again.
    json.dump({"title": "Dailies", "items": [{"target": path("plain.png")}, {"target": "tint", "frame": 3, "caption": "Third"}]}, open(path("list.json"), "w"))
    assert steer("playlist-load", "list.json") == {"ok": True, "count": 2}
    until("the first", lambda s: s["active_index"] == 0 and s["item"]["target"] == path("plain.png") and s["settled"])
    assert steer("playlist-select", "1") == {"ok": True, "index": 1}
    s = until("the second", lambda s: s["active_index"] == 1 and s["build_status"] == "ready")
    assert s["frame"] == 3 and s["caption"] == "Third" and s["playlist_title"] == "Dailies", s
    assert open(os.path.join(root, "built")).read() == "tint\nbroken\n", "a choice builds nothing"
    assert steer("playlist-select", "9", code=1)["error"] == "playlist index 9 out of range"
    steer("playlist-clear")
    s = until("nothing", lambda s: s["build_status"] == "idle")
    assert s["active_index"] == -1 and s["item"] is None and s["library_len"] == 2, s
    assert "no parameters" in steer("set", "green=1", code=1)["error"]
    assert steer("playlist-add", "tint") == {"ok": True, "index": 0, "count": 1}
    s = until("the film once more", lambda s: s["build_status"] == "ready" and s["item"]["target"] == "tint")
    assert s["item"]["subtitle"] == "Tint. One flat color.", s

    # The last note is there without asking, and a review goes to a session.
    cached = steer("state", "--cached")
    assert cached["pid"] == viewer.pid and cached["item"]["target"] == "tint", cached
    json.dump({"title": "tint", "frame": 3}, open(path("review.json"), "w"))
    sent = steer("steer", "--session", "ses_1", "--file", "review.json", "--message", "Fix this")
    assert sent["ok"] and sent["status"] == 200, sent
    letter = json.load(open(path("letter.json")))
    assert letter["delivery"] == "steer" and "Fix this" in letter["text"] and '"frame": 3' in letter["text"], letter
    assert "http://127.0.0.1:4096/api/session/ses_1/prompt" in open(path("curl.args")).read()
    assert not [n for n in os.listdir(folder) if n.startswith("steer-")], os.listdir(folder)

    assert steer("quit") == {"ok": True, "quitting": True}
    assert viewer.wait(timeout=15) == 0, open(path("viewer.log")).read()
finally:
    if viewer.poll() is None:
        viewer.kill()
        print(open(path("viewer.log")).read())
assert os.listdir(os.path.join(folder, "cmd")) == [] and os.listdir(os.path.join(folder, "reply")) == [], "messages are left"

# A list from a file, without a script. The second entry of it fills the library.
shot = lambda file: subprocess.run([path("run"), "--root", root, "--playlist", file, "--size", "320x180", "--jobs", "2", "--preview-shot", "list.png"], capture_output=True, text=True, timeout=30, cwd=stage)
done = shot("list.json")
assert done.returncode == 0 and os.path.exists(path("list.png")), done
open(path("bad.json"), "w").write("[")
assert shot("bad.json").returncode == 1 and "invalid playlist JSON" in shot("bad.json").stderr
assert "there is no file 'none.json'" in shot("none.json").stderr

# A folder that others can read is refused.
os.mkdir(path("open"), 0o755)
os.chmod(path("open"), 0o755)
done = subprocess.run([path("run"), "--root", root, "--headless", "--control-dir", path("open")], capture_output=True, text=True, timeout=30, cwd=stage)
assert done.returncode == 1 and "other people can read" in done.stderr, done
assert "other people can read" in steer("ping", "--control-dir", path("open"), code=1), "the client writes there"

left = subprocess.run(["pgrep", "-f", path("run")], capture_output=True, text=True).stdout.split()
assert not left, left
print("commandsviewer talk ok")
