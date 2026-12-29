"""The reports must be valid JSON with the numbers of upstream's tests."""
import json
import sys
from pathlib import Path

r = [json.loads(l) for l in (Path(sys.argv[1]) / "out.txt").read_text().splitlines() if l.startswith("{")]
flash_map, trace, general, red, calm = r
assert flash_map["path"] == 'a "map".png' and flash_map["max_cell"]["peak_flashes_per_s"] == 4
assert flash_map["max_cell"]["bbox"] == {"x": 14, "y": 0, "w": 1, "h": 1}
assert trace["cell"] == {"x": 15, "y": 0} and trace["peak_general_flashes_per_s"] == 4 and len(trace["frames"]) == 10
for f, row in enumerate(trace["frames"]):
    assert row["frame"] == f and abs(row["luma"] - f % 2) < 1e-4, row
    assert row["transitions"] == ([] if f == 0 else ["gen_up" if f % 2 else "gen_down"]), row
assert general["general"]["cell"] == {"x": 13, "y": 2} and general["saturated_red"] is None and not general["passed"]
assert red["saturated_red"]["frame"] == 6 and red["general"] is None and not red["passed"]
assert calm == {"passed": True, "max_flashes_per_s": 2, "general": None, "saturated_red": None}
