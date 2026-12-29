"""The reports are JSON with upstream's names, caps and numbers."""
import json
import math
import sys
from pathlib import Path

lines = (Path(sys.argv[1]) / "out.txt").read_text().splitlines()
docs = [json.loads(x) for x in lines if x.startswith("{")]
clean, full, three, heard = docs
top = "clean frames elapsed_ms max_shutter_step_px max_frame_step_px audit findings warnings first_defect defects audio_qa".split()
kinds = ("total motion pad dropped gpu_cap missing_scene_font clip clip_close_race overflow overlap zero contrast "
         "text_jitter blur_strobe_risk blur_snap_ghost oscillations audio").split()
for d in docs:
    assert list(d) == top and list(d["findings"]) == kinds
    assert d["findings"]["total"] == sum(v for k, v in d["findings"].items() if k != "total")
    assert d["clean"] == (d["findings"]["total"] == 0)
assert clean["clean"] and clean["first_defect"] is None and clean["defects"] == [] and clean["audio_qa"] is None
first = {"frame": 3, "rule": "contrast_low", "detail": 'a "faint" run', "bbox": {"x": 80, "y": 60.5, "w": 120, "h": 24}}
assert full["first_defect"] == full["defects"][0] == first and full["defects"][1]["bbox"] is None
assert full["warnings"] == ["nothing to see"]
pairs = full["audit"]["word_collision_details"]
assert len(pairs) == 8 and pairs[7]["text_a"] == "left7" and pairs[7]["gap_pt"] == -1 and pairs[7]["span_frames"] == 2
assert pairs[0]["bbox_a"]["x"] == 10 and pairs[0]["bbox_b"]["x"] == 49
assert len(three["audit"]["word_collision_details"]) == 3 and three["audit"]["word_collisions"] == 8
assert len(heard["audit"]["word_collision_details"]) == 8
assert heard["audio_qa"]["passed"] is False and heard["findings"]["audio"] == 1

# The limits of upstream's dark ground, and the peak of a full tone.
gate = next(x for x in lines if x.startswith("gate "))
peak = float(gate.split("dBTP=")[1].split(",")[0])
assert abs(peak) < 0.1 and math.isfinite(peak), gate
