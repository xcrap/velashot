"""Reads an exported EXR sequence again: the manifest, every hash, the pixels and the sound."""
import hashlib, json, os, struct, subprocess, sys
stage = sys.argv[1]
root = os.path.join(os.path.realpath(stage), "sequence")
full, plain = [json.loads(line) for line in open(os.path.join(stage, "out.txt"))]
out = os.path.join(root, "out")


def run(*args):
    return subprocess.run(args, check=True, capture_output=True).stdout


def digest(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


facts = "version revision range frames size rate pattern frame_bytes working_space working_format output_alpha transparent audio output_range clips_to_unit_range optical_glow".split()
sound = "sound audio_samples sample_rate audio_codec".split()
tail = "out manifest engine codec bytes elapsed_ms render_fps".split()
assert list(full) == ["ok"] + facts + sound + tail + ["manifest_sha256", "stream_renders"], list(full)
assert list(plain) == ["ok"] + facts + tail + ["stream_renders"], list(plain)
names = ["frame-%010d.exr" % n for n in range(5, 9)]
assert sorted(os.listdir(out)) == ["audio.wav"] + names + ["manifest.json"], os.listdir(out)
assert sorted(os.listdir(os.path.join(root, "plain"))) == ["frame-0000000000.exr", "manifest.json"]
text = open(os.path.join(out, "manifest.json")).read()
manifest = json.loads(text)
assert list(manifest) == facts + sound + ["sha256"] and text.endswith("}\n"), list(manifest)
assert text == json.dumps(manifest, separators=(",", ":")) + "\n", "one line without spaces"
for key in facts + sound:
    assert manifest[key] == full[key], key
assert manifest["sha256"] == {name: digest(os.path.join(out, name)) for name in names + ["audio.wav"]}
assert full["manifest_sha256"] == digest(os.path.join(out, "manifest.json"))
assert full["bytes"] == sum(os.path.getsize(os.path.join(out, name)) for name in os.listdir(out))
assert manifest["range"] == [5, 9] and manifest["frames"] == 4 and manifest["size"] == [24, 16]
assert (full["transparent"], plain["transparent"], full["audio"], plain["audio"]) == (False, True, True, False)
assert manifest["optical_glow"] == {"strength": 0.5, "radius": 64, "threshold": 1.25, "knee": 0.25, "tint": [1, 1, 1]}
# frame n starts at sample round(n * 48000 * 1001 / 30000), ties to even
samples = round(9 * 48000 * 1001 / 30000) - round(5 * 48000 * 1001 / 30000)
assert manifest["audio_samples"] == samples, (manifest["audio_samples"], samples)
raw = run("ffmpeg", "-v", "error", "-i", os.path.join(out, "audio.wav"), "-f", "f32le", "-")
assert len(raw) == samples * 8, len(raw)
right = struct.unpack("<%df" % (samples * 2), raw)[1::2]
assert max(abs(v - 0.5) for v in right) < 1e-3, "the level of the mix"
for n, name in enumerate(names, 5):
    path = os.path.join(out, name)
    assert os.path.getsize(path) == manifest["frame_bytes"], name
    # In the format of the file: a conversion by ffmpeg would cut everything above 1.
    raw = run("ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-")
    plane = 24 * 16
    kind = {8: "e", 16: "f"}[len(raw) // plane]
    values = struct.unpack("<%d%s" % (plane * 4, kind), raw)
    g, b, r, a = [values[i * plane:(i + 1) * plane] for i in range(4)]
    assert set(r) == {n * 0.25} and set(b) == {3.5} and set(a) == {1.0}, name
    assert all(g[i] == -(i % 24) / 8 for i in range(plane)), "values below zero stay"
print("ok")
