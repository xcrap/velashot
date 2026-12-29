"""The reports are JSON without undefined numbers."""
import json
import sys
from pathlib import Path

r = [json.loads(l) for l in (Path(sys.argv[1]) / "out.txt").read_text().splitlines() if l.startswith("{")]
assert [x["frame"] for x in r[0]["worst"]] == [83, 20, 50] and r[1]["median_offset_ms"] is None
assert r[2]["name"] == 'hit "one"' and r[2]["video_frame"] == 2 and r[3]["delta_ms"] is None and r[4]["video_ms"] is None
