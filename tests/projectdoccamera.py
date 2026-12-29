"""The cameras of tests/projectdoccamera.vel: Python projects a 5 x 5 grid on the rectangle with
each one and measures how far it is from where the track puts the grid."""
import json, math, os, sys

data = json.load(open(os.path.join(sys.argv[1], "camera.json"), encoding="utf-8"))
reply, track = data["reply"], data["track"]
focal, (cx, cy) = reply["calibration"]["focal_px"], reply["calibration"]["principal_px"]
half = [s / 2000 for s in reply["calibration"]["size_mm"]]
left, top = reply["calibration"]["corners"][0]
right, bottom = reply["calibration"]["corners"][2]
checked = 0
for row, seen in zip(reply["frames"], track["frames"]):
    assert row["frame"] == seen["frame"]
    if not row["valid"]:
        continue
    m = row["camera_to_world"]
    for i in range(3):
        for j in range(3):
            assert abs(sum(m[k][i] * m[k][j] for k in range(3)) - (i == j)) < 1e-12
    total = 0
    for j in range(-2, 3):
        for i in range(-2, 3):
            x, y = i * half[0] / 2, j * half[1] / 2
            u, v = (left + right) / 2 + i * (right - left) / 4, (top + bottom) / 2 - j * (bottom - top) / 4
            a, b, c = (r[0] * u + r[1] * v + r[2] for r in seen["motion"])
            p = [x - m[0][3], y - m[1][3], -m[2][3]]
            q = [sum(m[k][n] * p[k] for k in range(3)) for n in range(3)]
            assert q[2] < 0
            total += (cx - focal * q[0] / q[2] - a / c) ** 2 + (cy + focal * q[1] / q[2] - b / c) ** 2
    rms = math.sqrt(total / 25)
    assert abs(rms - row["residual_px"]) < 1e-6 * max(1, rms), (row["frame"], rms, row["residual_px"])
    if row["frame"] < 15:
        assert rms < 1e-6, (row["frame"], rms)
    else:
        assert rms > 0.1
    checked += 1
assert checked == 6
print(checked, "cameras agree with Python")
