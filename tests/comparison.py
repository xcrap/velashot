"""Offline regression tests for the upstream report and paired-film measurements."""
from pathlib import Path
import math
import sys
import subprocess as sp
import tempfile
import json

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "tools"))
import compare
import upstream

base = "f"*40
ids = ["%040x" % k for k in range(1, 219)]
def api(path):
    if path == "commits/HEAD":
        return {"sha": ids[-1]}
    assert path.startswith(f"compare/{base}...{ids[-1]}?per_page=100&page=")
    start = (int(path.split("=")[-1])-1)*100
    return {"status": "ahead", "ahead_by": len(ids), "behind_by": 0, "commits": [
        {"sha": sha, "commit": {"message": "fix(sim): <a>\nbody"}} for sha in ids[start:start+100]]}

result = upstream.compare(base, api)
assert result["count"] == 218 and [c["sha"] for c in result["commits"]] == ids
summary = upstream.report(result)
assert "sim (218)" in summary and "&lt;a&gt;" in summary and "<a>" not in summary
for status in ("diverged", "ahead"):
    def incomplete(path):
        return {**api(path), "status": status, "commits": []}
    try:
        upstream.compare(base, incomplete)
    except ValueError:
        pass
    else:
        raise AssertionError("an incomplete comparison must fail")

a, b = bytes([0, 4, 9]), bytes([1, 4, 7])
m = compare.metrics(a, b, (b, a))
assert m["mae"] == 1 and m["temporal_mae"] == 2 and m["peak"] == 2 and m["changed"] == 2
assert math.isclose(m["rmse"], math.sqrt(5/3))
assert compare.metrics(a, a, None)["temporal_mae"] is None
with tempfile.TemporaryDirectory(dir=sys.argv[1]) as tmp:
    path = Path(tmp).resolve()
    for name in ("target", "velashot"):
        folder = path/name
        folder.mkdir()
        binary = folder/"celadon"
        binary.write_text('''#!/usr/bin/python3
import sys, zlib, struct
from pathlib import Path
def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag+data))
head = b"\\x89PNG\\r\\n\\x1a\\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 16, 16, 8, 2, 0, 0, 0))
for i, frame in enumerate(sys.argv[4].split(",")):
    value = i if "--gpu" in sys.argv else 0
    data = zlib.compress((bytes([0]) + bytes([value])*48)*16)
    (Path(sys.argv[2])/(frame+".png")).write_bytes(head + chunk(b"IDAT",data) + chunk(b"IEND",b""))
''')
        binary.chmod(0o755)
    cmd = [root/"velashot", "compare", "--film", "celadon", "--size", "16x16", "--bloodshot", path/"target",
           "--velashot", path/"velashot", "--out", path, "--max-temporal", "0.5", "--min-speedup", "1000000", "--max-rss-ratio", "0"]
    p = sp.run(cmd, capture_output=True, text=True)
    assert p.returncode == 1, (p.stdout, p.stderr)
    receipt = next(path.glob("compare-*/report.json"))
    scene = json.loads(receipt.read_text())["scenes"]["celadon"]
    page = receipt.with_name("index.html").read_text()
    assert "__MEASUREMENTS__" not in page and "Difference ×6" in page and receipt.read_text() in page
    assert "<script src=" not in page and "https://" not in page
    invalid = sp.run(cmd + ["--bloodshot-revision", "</script>"], capture_output=True)
    assert invalid.returncode == 2
    assert scene["mae"] == 2 and scene["peak"] == 4 and scene["temporal_mae"] == 1

    report = json.loads(receipt.read_text())
    assert [v.split()[1] for v in report["failures"]] == ["temporal_mae", "speedup", "rss_ratio"]
    assert report["cooldown_seconds"] == 0
    assert scene["speedup"] > 0 and scene["rss_ratio"] > 0
    assert scene["engines"]["velashot"]["peak_rss_bytes"] > 0
    invalid = sp.run(cmd + ["--max-rss-ratio", "nan"], capture_output=True)
    assert invalid.returncode == 2
