"""Measure both renderers and the loudness mixer with clip-local volume keys."""
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import wave

stage = Path(sys.argv[1]).resolve()
program = [stage / "run", stage.parents[2]]


def ask(*words, status=0):
    p = subprocess.run([*program, *words], capture_output=True, text=True, timeout=60,
                       env=dict(os.environ, TMPDIR=str(work)))
    assert p.returncode == status, (words, p.returncode, p.stdout, p.stderr)
    return json.loads(p.stdout)


def wav(name, samples):
    with wave.open(str(work / name), "wb") as stream:
        stream.setparams((2, 2, 48000, 0, "NONE", ""))
        stream.writeframes(b"".join(struct.pack("<hh", *sample) for sample in samples))


def project(gain, sound="dc.wav", rate="24", duration=8, **fields):
    clip = {"id": "bed", "src": "s", "track": 0, "video": False,
            "at": 0, "in": 0, "duration": duration, "gain_db": gain, **fields}
    return {"version": 1, "rate": rate, "size": [64, 64], "media": {"s": sound}, "clips": [clip]}


def save(doc, name="cut.json"):
    path = work / name
    path.write_text(json.dumps(doc))
    return path


def render(doc, engine="ffmpeg", *bounds):
    output = work / "audio.mov"
    ask("render", save(doc), "--engine", engine, "--codec", "prores", "--replace", "-o", output, *bounds)
    return subprocess.check_output(["ffmpeg", "-v", "error", "-i", output, "-map", "0:a", "-f", "s16le", "-"])


def check(pcm, sample, db):
    got = struct.unpack_from("<hh", pcm, sample * 4)
    want = [round(x * 10 ** (db / 20)) for x in (16000, -8000)]
    assert all(abs(a - b) <= 3 for a, b in zip(got, want)), (sample, got, want)


def peak(pcm, a, b):
    return max(abs(x) for x, in struct.iter_unpack("<h", pcm[a * 4:b * 4]))


def edit(doc, ops):
    out = work / "edited.json"
    ask("apply", save(doc), "--ops", save(ops, "ops.json"), "-o", out, "--replace")
    return json.loads(out.read_text())


def envelope():
    keys = [{"at": 2, "value": 0}, {"at": 6, "value": -12}]
    for engine in ("ffmpeg", "metal"):
        full = render(project(keys), engine)
        for t, db in [(0, 0), (4000, 0), (8000, -6), (12000, -12), (15999, -12)]:
            check(full, t, db)
        part = render(project(keys), engine, "--from", "3", "--to", "7")
        assert part == full[6000 * 4:14000 * 4], (engine, len(part), len(full))

    hold = [{"at": 0, "value": 0, "ease": "hold"}, {"at": 4, "value": -12}]
    pcm = render(project(hold))
    check(pcm, 7999, 0)
    check(pcm, 8000, -12)
    smooth = [{"at": 0, "value": 0, "ease": "smooth"}, {"at": 8, "value": -12}]
    check(render(project(smooth)), 4000, -1.875)
    bezier = [dict(smooth[0], ease="bezier", bezier=[0.16, 1, 0.3, 1]), smooth[1]]
    assert struct.unpack_from("<h", render(project(bezier)), 8000 * 4)[0] < 6000

    # At 30000/1001 fps, three frames take 4805 samples, an odd count.
    odd = project([{"at": 0, "value": 0}, {"at": 3, "value": -6}], rate="30000/1001", duration=3)
    pcm = render(odd)
    check(pcm, 0, 0)
    check(pcm, 4804, -6)

    # Rejoining a split must not restart the tempo filter at the seam.
    for speed in ("1", "1/2"):
        doc = project(smooth, "tone.wav", speed=speed)
        halves = edit(doc, [{"op": "split", "id": "bed", "at": 4, "new_id": "right"}])
        for engine in ("ffmpeg", "metal"):
            assert render(doc, engine) == render(halves, engine), (speed, engine)

    # One retimed stream, with a different curve starting at the second clip.
    doc = project(0, "tone.wav", speed="1/2")
    halves = edit(doc, [{"op": "split", "id": "bed", "at": 4, "new_id": "right"}])
    halves["clips"][1]["gain_db"] = [{"at": 0, "value": 0}, {"at": 4, "value": -24}]
    before = render(doc)
    after = render(halves)
    assert before[:8000 * 4] == after[:8000 * 4]
    assert peak(after, 14000, 16000) < peak(before, 14000, 16000) / 4

    # A speed change must not move the key to an earlier project sample.
    fast = render(project(hold, "tone.wav", speed="2"))
    assert peak(fast, 6000, 8000) > 14000 and peak(fast, 8000, 14000) < 5000

    # Distinct filter inputs for overlapping curves with a delay and fades.
    layers = project(smooth, fade_out=2)
    layers["clips"].append(dict(layers["clips"][0], id="late", track=1, at=2,
                                duration=6, fade_in=2, gain_db=hold))
    both = render(layers)
    check(both, 0, 0)
    check(both, 8000, 20 * math.log10(1 + 10 ** (-6 / 20)))


def duck():
    tag = ask("audio-keys", work / "voice.wav", "--rate", "24", "--range", "0", "-18", "--tag-range")
    keys = tag["keys"]
    assert len(keys) >= 2 and "audio_range" in keys[0]
    doc = edit(project(0, "tone.wav", duration=24), [{"op": "set", "id": "bed", "fields": {"gain_db": keys}}])
    pcm = render(doc)
    assert peak(pcm, 20000, 28000) < peak(pcm, 0, 8000) / 4
    args = ["loudness", save(doc), "--target", "-24"]
    measurement = ask(*args)
    delta = measurement["gain_db"]
    assert delta < -1
    shifted = edit(doc, ask(*args, "--emit-ops"))["clips"][0]["gain_db"]
    assert len(shifted) == len(keys)
    for a, b in zip(keys, shifted):
        assert abs(b["value"] - a["value"] - delta) < 1e-6
        assert dict(a, value=b["value"]) == b

    # The meter enforces the same limit as the renderer and cleans up on failure.
    doc["clips"] = [dict(doc["clips"][0], id=f"c{i}", track=i) for i in range(65)]
    error = ask("loudness", save(doc), status=2)
    assert "64 varying" in error["message"], error


with tempfile.TemporaryDirectory(dir=stage) as folder:
    work = Path(folder)
    wav("dc.wav", [(16000, -8000)] * 48000)
    wav("voice.wav", [(0, 0)] * 12000 + [(26000, 26000)] * 24000 + [(0, 0)] * 12000)
    wav("tone.wav", ((round(16000 * math.sin(2 * math.pi * 440 * i / 48000)),) * 2 for i in range(48000)))
    envelope()
    duck()
    assert not list(work.rglob("gain-*.f32")) and not list(work.glob(".motion-*"))
print("sample gain, split, ducking and loudness ok")
