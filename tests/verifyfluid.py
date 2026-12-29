"""The expected numbers of the fluid gates, from the formulas in the literature."""
import math
import sys
from pathlib import Path

g, rho, sigma = 9.80665, 1060.0, 0.060
reach = math.sqrt(sigma / rho / g)
want = {
    ("R1", "30 deg"): 2 * reach * math.sin(math.radians(15)),
    ("R1", "45 deg"): 2 * reach * math.sin(math.radians(22.5)),
    ("A2", "e-fold"): 2.91 * math.sqrt(rho * 0.001**3 / sigma),
    ("A2", "main drops"): 5,
    ("A4", "tip extension"): rho * g * 0.33**2 / 2 / 40000,
    ("A1", "0.1 mm"): rho * g * 1e-8 / 3 / 0.005,
    ("A1", "0.3 mm"): rho * g * 9e-8 / 3 / 0.005,
    ("N1", "linear"): 0, ("N1", "angular"): 0, ("N2", "max deviation"): 0, ("N6", "ledger sum drift"): 0,
}
notes = {"R1": "no hysteresis", "A2": "Newtonian test liquid", "A4": "model: neo-Hookean", "A1": "Newtonian test liquid",
         "N1": "f64", "N2": "rendered volume", "N6": "6 buckets >= 0"}
units = {"R1": "m", "A2": "s count", "A4": "m", "A1": "m/s", "N1": "ratio", "N2": "ratio", "N6": "ratio"}
seen = set()
for line in (Path(sys.argv[1]) / "out.txt").read_text().splitlines():
    gate, status, label, expected, unit, note = line.split("|")
    assert status == "Pass" and note == notes[gate] and unit in units[gate].split(), line
    assert math.isclose(float(expected), want[gate, label], rel_tol=1e-14), line
    seen.add((gate, label))
assert seen == set(want), set(want) - seen
