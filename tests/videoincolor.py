"""Check the light that packages/videoin gives against the raw numbers of ffmpeg."""
import json
import math
import os
import struct
import subprocess
import sys

stage = sys.argv[1]
out = open(os.path.join(stage, 'out.txt')).read()
if 'skipped' in out:
    print(out)
    sys.exit(0)

W, H = 96, 64
MATRIX = {1: (0.2126, 0.0722), 5: (0.299, 0.114), 6: (0.299, 0.114), 7: (0.212, 0.087), 9: (0.2627, 0.0593)}
PRIMARIES = {
    1: (0.64, 0.33, 0.30, 0.60, 0.15, 0.06), 6: (0.63, 0.34, 0.31, 0.595, 0.155, 0.07),
    7: (0.63, 0.34, 0.31, 0.595, 0.155, 0.07), 9: (0.708, 0.292, 0.17, 0.797, 0.131, 0.046),
    12: (0.68, 0.32, 0.265, 0.69, 0.15, 0.06),
}


def solve(m, v):
    """Cramer's rule for three unknowns."""
    def det(a):
        return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
    d = det(m)
    return [det([[v[r] if c == k else m[r][c] for c in range(3)] for r in range(3)]) / d for k in range(3)]


def xyz(p):
    cols = [(p[i] / p[i + 1], 1, (1 - p[i] - p[i + 1]) / p[i + 1]) for i in (0, 2, 4)]
    m = [[cols[c][r] for c in range(3)] for r in range(3)]
    k = solve(m, (0.3127 / 0.329, 1, (1 - 0.3127 - 0.329) / 0.329))
    return [[m[r][c] * k[c] for c in range(3)] for r in range(3)]


def light(x, transfer):
    x = min(max(x, 0), 1)
    if transfer == 16:
        p = x ** (1 / 78.84375)
        return (max(p - 0.8359375, 0) / (18.8515625 - 18.6875 * p)) ** (1 / 0.1593017578125) * 10000 / 203
    if transfer == 18:
        a, b, c = 0.17883277, 0.28466892, 0.55991073
        return x * x / 3 if x <= 0.5 else (math.exp((x - c) / a) + b) / 12
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


count = 0
for line in out.splitlines():
    words = line.split()
    if len(words) != 6 or words[5] not in ('tv', 'pc'):
        continue
    name, primaries, transfer, matrix, full = words[0], int(words[2]), int(words[3]), int(words[4]), words[5] == 'pc'
    path = os.path.join(stage, name)
    plate = struct.unpack('<8Q%dd' % (W * H * 4), open(path + '.light', 'rb').read())[8:]
    if name == 'rgb.mov':
        raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', path, '-f', 'rawvideo', '-pix_fmt', 'bgra', '-'])
        got = open(path + '.bgra', 'rb').read()
        assert raw[2 * len(got):3 * len(got)] == got, 'lossless RGB changed'
        count += 1
        continue
    info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', path]))['streams'][0]
    form = info['pix_fmt']
    wide = '10le' in form
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', path, '-f', 'rawvideo', '-pix_fmt', form, '-'])
    across, down = (1, 1) if '444' in form else (2, 1) if '422' in form else (2, 2)
    cw, ch = W // across, H // down
    size = W * H + 2 * cw * ch
    all_ = struct.unpack('<%dH' % (len(raw) // 2), raw) if wide else raw
    assert len(all_) == size * 4, name
    f = all_[2 * size:3 * size]
    one = 4 if wide else 1
    top = 1023 if wide else 255
    mid_x = 'center' in name
    if matrix == 2:
        matrix = 6
    kr, kb = MATRIX[matrix]
    m = None
    if primaries in PRIMARIES and primaries != 1:
        source, target = xyz(PRIMARIES[primaries]), xyz(PRIMARIES[1])
        cols = [solve(target, [source[r][c] for r in range(3)]) for c in range(3)]
        m = [[cols[c][r] for c in range(3)] for r in range(3)]

    def chroma(plane, x, y):
        base = W * H + plane * cw * ch
        u = x if across == 1 else x / 2 - (0.25 if mid_x else 0)
        v = y if down == 1 else y / 2 - 0.25
        u, v = min(max(u, 0), cw - 1), min(max(v, 0), ch - 1)
        i, j = int(u), int(v)
        i1, j1 = min(i + 1, cw - 1), min(j + 1, ch - 1)
        a = f[base + j * cw + i] * (1 - u + i) + f[base + j * cw + i1] * (u - i)
        b = f[base + j1 * cw + i] * (1 - u + i) + f[base + j1 * cw + i1] * (u - i)
        return a * (1 - v + j) + b * (v - j)

    worst = total = 0
    for y in range(0, H, 3):
        for x in range(0, W, 3):
            Y, U, V = f[y * W + x], chroma(0, x, y), chroma(1, x, y)
            if full:
                Y, U, V = Y / top, (U - 128 * one) / top, (V - 128 * one) / top
            else:
                Y, U, V = (Y - 16 * one) / (219 * one), (U - 128 * one) / (224 * one), (V - 128 * one) / (224 * one)
            r, b = Y + 2 * (1 - kr) * V, Y + 2 * (1 - kb) * U
            g = (Y - kr * r - kb * b) / (1 - kr - kb)
            c = [light(v, transfer) for v in (r, g, b)]
            if transfer == 18:
                seen = 0.2627 * c[0] + 0.678 * c[1] + 0.0593 * c[2]
                c = [v * seen ** 0.2 * 1000 / 203 if seen > 0 else 0 for v in c]
            if m:
                c = [max(sum(m[r][k] * c[k] for k in range(3)), 0) for r in range(3)]
            at = (y * W + x) * 4
            assert plate[at + 3] == 1, name
            for k in range(3):
                # HDR light reaches 50, so compare the share above 1.
                e = abs(plate[at + k] - c[k]) / max(1, c[k])
                worst = max(worst, e)
                total += e
    mean = total / (22 * 32 * 3)
    print('%-16s primaries %d transfer %d matrix %d: mean %.6f worst %.6f' % (name, primaries, transfer, matrix, mean, worst))
    # Decoders may differ by a step for ProRes. H.264 and HEVC decode exactly.
    assert mean < (0.004 if 'prores' in name else 0.0005) and worst < (0.06 if 'prores' in name else 0.004), name
    count += 1
assert count == 13, count


def scene(v):
    x = abs(v)
    return math.copysign(x / 4.5 if x < 0.081242858 else ((x + 0.099296827) / 1.099296827) ** (1 / 0.45), v)


scenes = 0
for line in out.splitlines():
    words = line.split()
    if len(words) != 3 or words[1] != 'scene':
        continue
    name, full = words[0], words[2] == 'pc'
    path = os.path.join(stage, name)
    plate = struct.unpack('<8Q%dd' % (W * H * 4), open(path + '.light', 'rb').read())[8:]
    form = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', path]))['streams'][0]['pix_fmt']
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', path, '-f', 'rawvideo', '-pix_fmt', form, '-'])
    down = 1 if '422' in form else 2
    cw, ch = W // 2, H // down
    size = W * H + 2 * cw * ch
    f = struct.unpack('<%dH' % (len(raw) // 2), raw)[2 * size:3 * size]
    worst, low, high = 0, 0, 0
    for y in range(0, H, 3):
        for x in range(W):
            c = []
            for plane in range(2):
                base = W * H + plane * cw * ch
                u, v = min(x / 2, cw - 1), min(max(y / 2 - 0.25, 0), ch - 1) if down == 2 else y
                i, j = int(u), int(v)
                i1, j1 = min(i + 1, cw - 1), min(j + 1, ch - 1)
                a = f[base + j * cw + i] * (1 - u + i) + f[base + j * cw + i1] * (u - i)
                b = f[base + j1 * cw + i] * (1 - u + i) + f[base + j1 * cw + i1] * (u - i)
                c.append((a * (1 - v + j) + b * (v - j) - 512) / (1023 if full else 896))
            l = f[y * W + x] / 1023 if full else (f[y * W + x] - 64) / 876
            want = [scene(v) for v in (l + 1.5748 * c[1], l - 0.187324273 * c[0] - 0.468124273 * c[1], l + 1.8556 * c[0])]
            at = (y * W + x) * 4
            assert plate[at + 3] == 1, name
            for k in range(3):
                worst = max(worst, abs(plate[at + k] - want[k]) / max(1, abs(want[k])))
                low, high = min(low, plate[at + k]), max(high, plate[at + k])
    print('%-16s scene: worst %.7f from %.3f to %.3f' % (name, worst, low, high))
    assert worst < 2e-6 and low < -0.05 and high > 1.3, name
    scenes += 1
assert scenes == 3, scenes
