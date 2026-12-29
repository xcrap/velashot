"""Count the flashes of the noisy frames again, cell by cell over all time."""
import json
import sys
from pathlib import Path

stage = Path(sys.argv[1])
W, H, N, GW, GH, FPS = 96, 60, 40, 64, 48, 12
data = (stage / "frames.rgb").read_bytes()
assert len(data) == W * H * 3 * N
lut = [c / 255 / 12.92 if c / 255 <= 0.04045 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in range(256)]
trace, peaks = [], []
for line in (stage / "out.txt").read_text().splitlines():
    kind, rest = line.split(" ", 1)
    if kind == "trace":
        trace.append(list(map(float, rest.split())))
    elif kind == "peak":
        peaks.append(list(map(int, rest.split())))
    else:
        report = json.loads(rest)

frames = []
for f in range(N):
    at = f * W * H * 3
    cells = []
    for y in range(GH):
        ys = range(y * H // GH, max((y + 1) * H // GH, y * H // GH + 1))
        for x in range(GW):
            xs = range(x * W // GW, max((x + 1) * W // GW, x * W // GW + 1))
            n = len(xs) * len(ys)
            cells.append([sum(lut[data[at + (j * W + i) * 3 + c]] for j in ys for i in xs) / n for c in range(3)])
    frames.append(cells)


def turns(values, full, step, dark):
    """Steps of one cell: +1 up, -1 down, 0 none."""
    out, way, low, high = [0], 0, values[0], values[0]
    fl = fh = full[0]
    for v, s in zip(values[1:], full[1:]):
        if way <= 0 and v < low:
            low, fl = v, s
        if way >= 0 and v > high:
            high, fh = v, s
        turn = 0
        if way <= 0 and v - low >= step and low < dark and (s or fl):
            turn = 1
        elif way >= 0 and high - v >= step and v < dark and (s or fh):
            turn = -1
        if turn:
            way, low, high, fl, fh = turn, v, v, s, s
        out.append(turn)
    return out


general, reds = [], []
for c in range(GW * GH):
    series = [f[c] for f in frames]
    y = [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b in series]
    red = [max((r - g - b) * 320, 0) for r, g, b in series]
    full = [r + g + b > 0 and r / (r + g + b) >= 0.8 for r, g, b in series]
    rates = []
    for t in (turns(y, [True] * N, 0.1, 0.8), turns(red, full, 20, 1e9)):
        rates.append([min(t[max(0, f - FPS + 1):f + 1].count(1), t[max(0, f - FPS + 1):f + 1].count(-1)) for f in range(N)])
    assert peaks[c] == [max(rates[0]), max(rates[1])], (c, peaks[c], [max(r) for r in rates])
    general.append(rates[0])
    reds.append(rates[1])
    if c == 2 * GW + 3:
        for f in range(N):
            assert abs(trace[f][0] - y[f]) < 1e-9 and abs(trace[f][1] - red[f]) < 1e-6
            assert trace[f][3:5] == [rates[0][f], rates[1][f]]
for f in range(1, N):
    d = sum(abs(p - q) for a, b in zip(frames[f], frames[f - 1]) for p, q in zip(a, b)) / 3 / GW / GH
    assert abs(d - trace[f][5]) < 1e-9
assert report["peak_general_flashes_per_s"] == max(map(max, general)) > 3
assert report["peak_red_flashes_per_s"] == max(map(max, reds)) > 0

ww, wh = 21, 16
spans = []
for f in range(1, N):
    for name, rates in (("general", general), ("saturated_red", reds)):
        bad = [r[f] > 3 for r in rates]
        if not any(bad):
            continue
        if sum(bad) / len(bad) >= 0.25:
            scope, area = "full_frame", sum(bad) / len(bad)
        else:
            area = max(sum(bad[j * GW + i] for j in range(y, y + wh) for i in range(x, x + ww))
                       for y in range(GH - wh + 1) for x in range(GW - ww + 1)) / ww / wh
            scope = "local_window" if area >= 0.25 else "small_patch" if area >= 0.02 else None
        if scope is None:
            continue
        last = next((s for s in reversed(spans) if s[:2] == [name, scope]), None)
        if last and last[3] + 1 == f:
            last[3], last[4] = f, max(last[4], area)
        else:
            spans.append([name, scope, f, f, area])
got = [[s["kind"], s["scope"], s["start_frame"], s["end_frame"]] for s in report["flash_spans"]]
assert got == [s[:4] for s in spans] and got, (got, spans)
assert all(abs(s["peak_area_frac"] - t[4]) < 1e-4 for s, t in zip(report["flash_spans"], spans))
print(len(got), "spans agree:", sorted({(s[0], s[1]) for s in got}))
