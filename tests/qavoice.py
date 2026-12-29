"""The reports are JSON without undefined numbers."""
import json
import sys
from pathlib import Path

lines = (Path(sys.argv[1]) / "out.txt").read_text().splitlines()
a, b, c = (json.loads(l) for l in lines if l.startswith("{"))
assert a["passed"] and not b["passed"] and c["active_windows"] == 0 and c["min_snr_db"] is None
assert b["worst_intervals"][0]["snr_db"] < -9.7
