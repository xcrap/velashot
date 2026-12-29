"""Measures the masters and the plans again, with ffmpeg on its own."""
import json, os, re, subprocess, sys
stage = sys.argv[1]
said = {}
for line in open(os.path.join(stage, "out.txt")):
    name, rest = line.split(" ", 1)
    said[name] = json.loads(rest)


def level(name, *extra):
    path = os.path.join(stage, "media", name)
    text = subprocess.run(["ffmpeg", "-nostdin", "-i", path, "-af", ",".join(extra + ("ebur128=peak=true",)), "-f", "null", "-"], check=True, capture_output=True, text=True).stderr
    text = text[text.rindex("Summary:"):]
    return float(re.search(r"I:\s+(-?[\d.]+) LUFS", text)[1]), float(re.search(r"Peak:\s+(-?[\d.]+) dBFS", text)[1])


head = ["revision", "stage", "range", "samples", "target_lufs", "ceiling_dbtp", "integrated_lufs", "true_peak_dbtp", "gain_db"]
m = said["master"]
assert list(m) == ["ok"] + head + ["status", "wav_samples", "limiter_db", "input_lufs", "input_dbtp", "ops", "master_id", "master_out", "sha256"], list(m)
assert m["status"] == "ok" and abs(m["integrated_lufs"] + 8) <= 0.05 and m["true_peak_dbtp"] <= -1 and m["limiter_db"] is not None, m
loud, peak = level("master.wav")
assert abs(loud - m["integrated_lufs"]) <= 0.06 and abs(peak - m["true_peak_dbtp"]) < 0.15, (loud, peak, m)
raw = subprocess.run(["shasum", "-a", "256", os.path.join(stage, "media", "master.wav")], check=True, capture_output=True, text=True).stdout
assert raw.split()[0] == m["sha256"]
assert [o["op"] for o in m["ops"]] == ["guard", "media", "set", "add"]
assert m["ops"][1] == {"op": "media", "id": "master", "path": "master.wav"}, m["ops"]
assert m["ops"][2]["fields"] == {"audio": False, "video": False}
assert m["ops"][3]["clip"] == {"id": "master", "src": "master", "track": 1, "at": 0, "in": 0, "duration": 48, "audio": True, "video": False}
o = said["odd"]
assert (o["samples"], o["wav_samples"]) == (36837, 36837) or o["wav_samples"] == o["samples"] + 1, o
t = said["two"]
assert list(t) == ["ok"] + head + ["project_peak_dbtp", "limited_by", "status", "gain_scope", "predicted_lufs", "predicted_project_dbtp"], list(t)
sine = level("sine.wav")
# One second at +0.3 dB and one at -6 dB; the second is within the gate.
want = -16 - t["integrated_lufs"]
assert t["limited_by"] is None and abs(t["gain_db"] - want) < 0.0051, t
assert abs(t["true_peak_dbtp"] - (sine[1] + 0.3)) < 0.1, (t, sine)
p = said["part"]
assert p["range"] == [24, 48] and p["target_lufs"] == -20.5 and abs(p["integrated_lufs"] - (sine[0] - 6)) < 0.15, (p, sine)
assert abs(p["project_peak_dbtp"] - t["true_peak_dbtp"]) < 0.002
ops = said["ops"]
assert ops[0]["op"] == "guard" and ops[0]["revision"] == t["revision"]
gains = [x["fields"]["gain_db"] for x in ops[1:]]
assert gains == [0.30000000000000004 + t["gain_db"], -6 + t["gain_db"]] or max(abs(a - b) for a, b in zip(gains, [0.3 + t["gain_db"], -6 + t["gain_db"]])) < 1e-12, gains
assert said["still"]["status"] == "silence" and said["still"]["integrated_lufs"] is None
assert said["short"]["status"] == "too_short" and said["short"]["true_peak_dbtp"] is not None
assert said["mute"]["status"] == "no_audio", said["mute"]
print("masters measure as they say")
