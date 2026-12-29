"""Every JSON text of the command must be valid, without NaN, and agree with its status."""
import json
import sys
from pathlib import Path


def bad(x):
    raise ValueError(x)


rows = [l for l in (Path(sys.argv[1]) / "out.txt").read_text().splitlines() if l.startswith("{")]
got = [json.loads(l, parse_constant=bad) for l in rows]
assert len(got) == 9, len(got)
order = ["passed", "picture", "audio", "sections", "stems", "chroma", "loop_seam", "seam", "join", "flicker", "spec_out",
         "seam_wave_out", "cues", "flash_map", "flash_trace", "strict_peak", "sync", "dialogue_snr"]
for g in got:
    assert [k for k in order if k in g] == list(g), list(g)
flash, peak, boil, tone, stems, cues, voice, sync, movie = got
assert flash["picture"]["frames"] == 10 and len(flash["flash_trace"]["frames"]) == 10
assert not peak["passed"] and peak["picture"]["passed"]
assert not boil["passed"] and not boil["flicker"]["passed"] and boil["flicker"]["triples"] == 3
assert tone["passed"] and tone["audio"]["passed"]
assert [s["name"] for s in stems["sections"]] == ["a", "b"] and [s["name"] for s in stems["stems"]] == ["lead", "ref"]
assert all(len(s["sections"]) == 2 for s in stems["stems"]) and all(len(c["bins"]) == 12 for c in stems["chroma"])
assert [c["name"] for c in cues["cues"]] == ["start", "0.1"]
assert [w["frame"] for w in sync["sync"]["worst"]] == [83, 20, 50]
assert not voice["passed"] and voice["picture"] is None and voice["dialogue_snr"]["min_snr_db"] < 0
assert movie["picture"]["frames"] == 12 and abs(movie["picture"]["fps"] - 20) < 1e-3
