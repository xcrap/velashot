"""Decode the pictures of tests/measurecli.vel and work its reports out again."""
import json
import math
import struct
import sys
import zlib

root = sys.argv[1]
out = open(root + "/out.txt").read().splitlines()


def told(name):
    return json.loads([l for l in out if l.startswith(name + " {")][0][len(name) + 1:])


def png(path):
    d = open(root + "/" + path, "rb").read()
    assert d[:8] == b"\x89PNG\r\n\x1a\n", path
    at, body, head = 8, b"", None
    while at < len(d):
        n, kind = struct.unpack(">I4s", d[at:at + 8])
        part = d[at + 8:at + 8 + n]
        assert zlib.crc32(kind + part) == struct.unpack(">I", d[at + 8 + n:at + 12 + n])[0]
        if kind == b"IHDR":
            head = struct.unpack(">IIBBBBB", part)
        if kind == b"IDAT":
            body += part
        at += 12 + n
    w, h, depth, kind = head[:4]
    c = {2: 3, 6: 4}[kind]
    raw, rows, last = zlib.decompress(body), [], bytes(w * c)
    for y in range(h):
        f, line = raw[y * (w * c + 1)], bytearray(raw[y * (w * c + 1) + 1:(y + 1) * (w * c + 1)])
        for i in range(w * c):
            a = line[i - c] if i >= c else 0
            b = last[i]
            q = last[i - c] if i >= c else 0
            p = a + b - q
            near = min((abs(p - a), 0, a), (abs(p - b), 1, b), (abs(p - q), 2, q))[2]
            line[i] = (line[i] + (0, a, b, (a + b) // 2, near)[f]) & 255
        rows.append(bytes(line))
        last = line
    return w, h, c, rows


def close(got, want, eps, what):
    assert abs(got - want) <= eps, (what, got, want)


def whole(a, b, r):
    w, h, _, x = png(a)
    y = png(b)[3]
    d = [[q - p for p, q in zip(x[j][c::3], y[j][c::3])] for j in range(h) for c in range(3)]
    flat = [v for row in d for v in row]
    mae = sum(map(abs, flat)) / len(flat)
    mse = sum(v * v for v in flat) / len(flat)
    close(r["mae"], mae, 1e-4, "mae")
    close(r["rmse"], math.sqrt(mse), 1e-4, "rmse")
    close(r["psnr_db"], 10 * math.log10(255 * 255 / mse), 1e-3, "psnr")
    assert r["max_err"] == max(map(abs, flat))
    for c in range(3):
        one = [v for row in d[c::3] for v in row]
        close(r["bias_rgb"][c], sum(one) / len(one), 1e-3, "bias")
    return w, h, x, y


far = told("far")
whole("cli/a.png", "cli/d.png", far)
assert far["ssim"] < 1 and all(far[k] > 0 for k in ("delta_e76_mean", "delta_e00_mean", "delta_e00_p95", "delta_e00_max"))

near = told("near")
assert near == json.load(open(root + "/cli/first/report.json"))
w, h, x, y = whole("cli/ref.png", "cli/ren.png", near)
mask = lambda rows: [[max(abs(rows[j][i * 3 + c] - near["bg_rgb"][c]) for c in range(3)) > 18 for i in range(w)] for j in range(h)]
p, q = mask(x), mask(y)
both = sum(s and t for a, b in zip(p, q) for s, t in zip(a, b))
some = sum(s or t for a, b in zip(p, q) for s, t in zip(a, b))
close(near["iou"], both / some, 1e-5, "iou")
assert near["ref_area_px"] == sum(map(sum, p)) and near["ren_area_px"] == sum(map(sum, q))
close(near["dx_px"], 3, 1e-9, "shift")
assert near["align"]["enabled"] and (near["align"]["best_dx"], near["align"]["best_dy"]) in ((-3, 0), (3, 0)), near["align"]
for one in near["patches"]:
    x0, y0, x1, y1 = one["rect"]
    for rows, key in ((x, "ref_mean"), (y, "ren_mean")):
        for c in range(3):
            v = [rows[j][i * 3 + c] for j in range(y0, y1) for i in range(x0, x1)]
            close(one[key][c], sum(v) / len(v), 0.0051, key)
assert [t["mae"] for t in near["tiles"]] == sorted((t["mae"] for t in near["tiles"]), reverse=True) and len(near["tiles"]) == 6
for t in near["tiles"]:
    x0, y0, x1, y1 = t["rect"]
    v = [abs(x[j][i] - y[j][i]) for j in range(y0, y1) for i in range(x0 * 3, x1 * 3)]
    close(t["mae"], sum(v) / len(v), 0.00051, "tile")
assert [s["x"] for s in near["profile"]] == [10, 45, 80, 115, 150]
for s in near["profile"]:
    assert s["ref"] == [x[60][int(s["x"]) * 3 + c] for c in range(3)] and s["ren"] == [y[60][int(s["x"]) * 3 + c] for c in range(3)]
for name, channels in (("compare", 3), ("crops", 3), ("heatmap", 3), ("grid", 3), ("mask", 4)):
    sw, sh, c, rows = png("cli/first/%s.png" % name)
    assert c == channels and sw >= 160 and sh >= 120, name
rows = png("cli/first/mask.png")[3]
for j in range(h):
    for i in range(w):
        want = 200 if p[j][i] and q[j][i] else 230 if p[j][i] or q[j][i] else 0
        assert rows[j][i * 4 + 3] == want, ("mask", i, j)

# The same light on either side of the camera's curve.
solved, look = told("solved"), told("look")
assert solved["mode"] == "forward" and solved["input_linear"] == [0.18] * 3
# AgX has middle grey at half of its scale, and keeps a grey grey.
assert all(abs(v - 0.5) < 1e-3 for v in solved["srgb_01"]), solved
assert look["mode"] == "inverse" and look["grade"] == "kodak_5219_35mm"
for c in range(3):
    close(look["exposed_radiance"][c], look["scene_radiance"][c] * 1.5, 2e-6, "exposed")
    close(look["lambert_albedo"][c], look["scene_radiance"][c] * math.pi / 2, 2e-6, "albedo")

lights = told("lights")
v = [abs(x[j][i * 3 + c] - y[j][i * 3 + c]) for j in range(h) for i in range(w) if p[j][i] or q[j][i] for c in range(3)]
assert lights["fg_px"] * 3 == len(v)
close(lights["fg_mae"], sum(v) / len(v), 1e-4, "relight")


# A camera with y up that looks from eye to target.
def seen(r, points, w, h):
    sub = lambda a, b: [i - j for i, j in zip(a, b)]
    dot = lambda a, b: sum(i * j for i, j in zip(a, b))
    cross = lambda a, b: [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    unit = lambda a: [i / math.sqrt(dot(a, a)) for i in a]
    f = unit(sub(r["target"], r["eye"]))
    right = unit(cross(f, [0, 1, 0]))
    up = cross(right, f)
    k = h / 2 / math.tan(math.radians(r["fov_y_deg"]) / 2)
    for point in points:
        d = sub(point, r["eye"])
        yield w / 2 + dot(d, right) / dot(d, f) * k, h / 2 - dot(d, up) / dot(d, f) * k, k / dot(d, f)


box = told("box")
assert box["fov_y_deg"] == 40 and box["distance"] > 5 and box["eye"][2] > 5
(cx, cy, scale), = seen(box, [(0, 0, 0)], 1000, 1000)
close(cx, 500, 0.01, "center")
close(scale * math.sqrt(3), 250, 0.01, "radius")
fit = told("points")
pixels = [(700, 800), (1200, 800), (1200, 300), (700, 300), (950, 550)]
got = list(seen(fit, [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0), (0, 0, 1)], 1920, 1080))
error = math.sqrt(sum((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 for a, b in zip(got, pixels)) / 5)
close(fit["reproj_err_px"], error, 0.01, "points")

# A disc of radius 40 around pixel 70, 60.
c = told("contour")
assert c["bbox"] == [31, 21, 110, 100] and c["area_px"] == sum(map(sum, p)), c
close(c["exponent"], 2, 0.15, "a circle of whole pixels")
print("the reports agree")
