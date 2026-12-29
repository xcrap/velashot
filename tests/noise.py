"""Repeat upstream's f32 noise in Python and compare it with packages/noise.

Every step below rounds to f32, as in core/noise/*.blood. The limits are a
little above the largest differences seen, which are the cost of upstream's f32.
"""
import math, struct, sys

M = 0xFFFFFFFF
number = lambda s: struct.unpack("<d", struct.pack("<Q", int(s)))[0]


def r32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


class F(float):
    """A float that rounds to f32 after each operation."""

    def __new__(cls, x):
        return float.__new__(cls, r32(x))

    def __add__(a, b): return F(float(a) + float(F(b)))
    def __sub__(a, b): return F(float(a) - float(F(b)))
    def __mul__(a, b): return F(float(a) * float(F(b)))
    def __truediv__(a, b): return F(float(a) / float(F(b)))
    def __rsub__(a, b): return F(float(F(b)) - float(a))
    def __rtruediv__(a, b): return F(float(F(b)) / float(a))
    def __neg__(a): return F(-float(a))
    def __abs__(a): return F(abs(float(a)))
    __radd__ = __add__
    __rmul__ = __mul__


ZERO, ONE = F(0), F(1)


def root(x):
    return F(math.sqrt(float(x)))


def mix(n):
    s = (n * 747796405 + 2891336453) & M
    m = (((s >> ((s >> 28) + 4)) ^ s) * 277803737) & M
    return (m >> 22) ^ m


def h4(seed, x, y=0, z=0, w=0):
    return mix(((x * 0x9E3779B1 + y * 0x85EBCA77 + z * 0xC2B2AE3D + w * 0x27D4EB2F) ^ seed) & M)


def signed(h):
    return F(h >> 8) * (1 / 8388608) - 1


S2, S3 = 0.70710678, 0.57735027


def g2(h):
    i = h & 7
    return (F([1, -1, 0, 0, S2, -S2, S2, -S2][i]), F([0, 0, 1, -1, S2, S2, -S2, -S2][i]))


def g3(h):
    i = (h >> 2) % 3
    u = F(-S2 if h & 1 else S2)
    v = F(-S2 if h & 2 else S2)
    return [(u, v, ZERO), (u, ZERO, v), (ZERO, u, v)][i]


def g4(h):
    signs = [F(-S3 if h >> k & 1 else S3) for k in range(3)]
    signs.insert(h >> 3 & 3, ZERO)
    return tuple(signs)


def fade(f):
    return f * f * f * (f * (f * 6 - 15) + 10)


def rectilinear(seed, p, perlin):
    """value2/3/4 and perlin2/3/4 as one sum over the corners of the cell."""
    n = len(p)
    cell = [math.floor(x) for x in p]
    f = [F(float(x) - c) for x, c in zip(p, cell)]
    t = [fade(x) for x in f]
    slope = [30 * (x * (1 - x)) * (x * (1 - x)) for x in f]
    value, grad = ZERO, [ZERO] * n
    for k in range(1 << n):
        o = [k >> a & 1 for a in range(n)]
        h = h4(seed, *[c + b for c, b in zip(cell, o)])
        weight = [t[a] if o[a] else 1 - t[a] for a in range(n)]
        if perlin:
            g = {2: g2, 3: g3, 4: g4}[n](h)
            d = ZERO
            for a in range(n):
                d = d + g[a] * (f[a] - o[a])
        else:
            g, d = [ZERO] * n, signed(h)
        w = ONE
        for a in range(n):
            w = w * weight[a]
        value = value + w * d
        for a in range(n):
            other = slope[a] if o[a] else -slope[a]
            for b in range(n):
                if b != a:
                    other = other * weight[b]
            grad[a] = grad[a] + g[a] * w + other * d
    gain = {2: 1.41421356, 3: 1.15470054, 4: 1}[n] if perlin else 1
    return [value * gain] + [g * gain for g in grad]


def simplex(seed, p):
    n = len(p)
    skew = sum(float(x) for x in p) * {2: 0.3660254037844386, 3: 0.3333333333333333, 4: 0.30901699437494745}[n]
    unskew = F({2: 0.2113248654, 3: 0.1666666667, 4: 0.1381966011}[n])
    at = [float(x) + skew for x in p]
    cell = [math.floor(x) for x in at]
    f = [F(x - c) for x, c in zip(at, cell)]
    total = ZERO
    for x in f:
        total = total + x
    origin = total * unskew
    rank = [0] * n
    for a in range(n):
        for b in range(a + 1, n):
            rank[b if f[a] >= f[b] else a] += 1
    value, grad = ZERO, [ZERO] * n
    for k in range(n + 1):
        o = [int(k > r) for r in rank]
        d = [f[a] - o[a] + (F(k) * unskew - origin) for a in range(n)]
        r2 = ZERO
        for x in d:
            r2 = r2 + x * x
        t = 0.5 - r2
        if t > 0:
            g = {2: g2, 3: g3, 4: g4}[n](h4(seed, *[c + b for c, b in zip(cell, o)]))
            dot = ZERO
            for a in range(n):
                dot = dot + g[a] * d[a]
            t3 = t * t * t
            value = value + t3 * t * dot
            for a in range(n):
                grad[a] = grad[a] + (t3 * t * g[a] + -8 * t3 * dot * d[a])
    return [value * 96] + [g * 96 for g in grad]


def jitter(h):
    return (F(h & 65535) + 0.5) * (1 / 65536)


def worley(seed, p):
    n = len(p)
    cell = [math.floor(x) for x in p]
    f = [F(float(x) - c) for x, c in zip(p, cell)]
    found = []
    for k in range(5 ** n):
        o = [k // 5 ** a % 5 - 2 for a in range(n)]
        gap = sum((x - f[a] if x > 0 else f[a] - x - 1 if x < 0 else 0) ** 2 for a, x in enumerate(o))
        if gap > 4:
            continue
        at = [c + b for c, b in zip(cell, o)]
        h, g = h4(seed, *at), h4(seed ^ 0xB5297A4D, *at)
        site = [jitter(h), jitter(h >> 16), jitter(g), jitter(g >> 16)]
        d = [f[a] - o[a] - site[a] for a in range(n)]
        r2 = ZERO
        for x in d:
            r2 = r2 + x * x
        found.append((r2, d))
    found.sort(key=lambda e: float(e[0]))
    return [[root(r2)] + [x * (1 / root(r2)) for x in d] for r2, d in found[:2]]


def fold(kind, v):
    sign = 1 if v > 0 else -1 if v < 0 else 0
    if kind == 0:
        return v, ONE
    if kind == 1:
        return abs(v), F(sign)
    ridge = 1 - abs(v)
    return ridge * ridge, -2 * ridge * sign


def fractal(seed, p, octaves, kind, basis):
    freq, amp, weight, value, grad = ONE, ONE, ZERO, ZERO, [ZERO] * len(p)
    for _ in range(octaves):
        q = [x * freq for x in p]
        s = simplex(seed, q) if basis == 2 else rectilinear(seed, q, basis == 1)
        v, dv = fold(kind, s[0])
        value = value + amp * v
        grad = [g + d * (amp * freq * dv) for g, d in zip(grad, s[1:])]
        weight, freq, amp = weight + amp, freq * 2, amp * 0.5
    return [value / weight] + [g * (1 / weight) for g in grad]


def curl(seed, p):
    a, b, c = (simplex(seed ^ k, p) for k in (0, 0x68BC21EB, 0x02E5BE93))
    return [0, c[2] - b[3], a[3] - c[1], b[1] - a[2]]


def wiggle(seed, hz, scale, octaves, t):
    value, rate, scale = ZERO, ZERO, F(scale)
    for i in range(octaves):
        u = t * hz + (h4(seed, 0, i, 1) >> 8) / 16777216
        knot = math.floor(u)
        f = F(u - knot)
        a, b = signed(h4(seed, knot, i)), signed(h4(seed, knot + 1, i))
        s = f * (1 - f)
        value = value + scale * (a + (b - a) * fade(f))
        rate = rate + scale * (b - a) * F(hz) * (30 * s * s)
        hz, scale = hz * 2, scale * 0.5
    return [value, rate]


def value_tile(seed, u, v, px, py):
    sx, sy = (float(u) - math.floor(u)) * px, (float(v) - math.floor(v)) * py
    x, y = math.floor(sx), math.floor(sy)
    unit = lambda i, j: F(h4(seed, i % px, j % py) >> 8) * (1 / 16777216)
    tx, ty = fade(F(sx - x)), fade(F(sy - y))
    a, b, c, d = unit(x, y), unit(x + 1, y), unit(x, y + 1), unit(x + 1, y + 1)
    ab, cd = a + (b - a) * tx, c + (d - c) * tx
    return ab + (cd - ab) * ty


def fbm_tile(seed, u, v, px, py, octaves):
    total, weight, amp = ZERO, ZERO, ONE
    for o in range(octaves):
        total = total + amp * value_tile(seed ^ (o * 0x9E3779B1 & M), u, v, px, py)
        weight, amp, px, py = weight + amp, amp * 0.5, px * 2, py * 2
    return total / weight


def worley_tile(seed, u, v, px, py):
    sx, sy = (float(u) - math.floor(u)) * px, (float(v) - math.floor(v)) * py
    x, y = math.floor(sx), math.floor(sy)
    found = []
    for j in range(-2, 3):
        for i in range(-2, 3):
            h = h4(seed, (x + i) % px, (y + j) % py)
            dx, dy = F(sx - x) - i - jitter(h), F(sy - y) - j - jitter(h >> 16)
            found.append(dx * dx + dy * dy)
    a, b = (root(r) for r in sorted(found, key=float)[:2])
    return a, b - a


# ── fractal_noise.blood. A grey is (value, x slope, y slope). ──


def axes(rotation, sx, sy, ox, oy):
    angle = F(rotation) * 0.01745329252
    return F(math.cos(angle)), F(math.sin(angle)), 100 / F(sx), 100 / F(sy), F(ox) * 0.015625, F(oy) * 0.015625


def add(a, b, k):
    return tuple(x + F(k) * y for x, y in zip(a, b))


def scale(a, k):
    return tuple(x * k for x in a)


def remap(s, value, slope):
    return (value, s[1] * slope, s[2] * slope)


def transform(p, a):
    c, s, sx, sy, ox, oy = a
    x, y = (p[0][0] - ox,) + p[0][1:], (p[1][0] - oy,) + p[1][1:]
    return scale(add(scale(x, c), y, s), sx), scale(add(scale(y, c), x, -s), sy)


def cubic(t):
    t2 = t * t
    return [t * (-0.5 + t * (1 - 0.5 * t)), 1 + t2 * (-2.5 + 1.5 * t), t * (0.5 + t * (2 - 1.5 * t)), t2 * (-0.5 + 0.5 * t)]


def cubic_slope(t):
    return [-0.5 + t * (2 - 1.5 * t), t * (-5 + 4.5 * t), 0.5 + t * (4 - 4.5 * t), t * (-1 + 1.5 * t)]


def total(values):
    out = ZERO
    for v in values:
        out = out + v
    return out


def read(seed, layer, mode, turns, p):
    x, y = p[0][0], p[1][0]
    ix, iy = math.floor(x), math.floor(y)
    fx, fy = F(float(x) - ix), F(float(y) - iy)
    u = math.floor(turns * 67108864 + 0.5) / 16777216
    k = math.floor(u)
    wt = cubic(F(u - k))
    knot = lambda i, j: total(signed(h4(seed, i, j, k - 1 + n, layer)) * wt[n] for n in range(4))
    if mode == 3:
        wx, wy, sx, sy = cubic(fx), cubic(fy), cubic_slope(fx), cubic_slope(fy)
        grid = [[knot(ix - 1 + i, iy - 1 + j) for i in range(4)] for j in range(4)]
        dot = lambda a, b: total(m * n for m, n in zip(a, b))
        rows, rises = [dot(r, wx) for r in grid], [dot(r, sx) for r in grid]
        value, gx, gy = dot(rows, wy), dot(rises, wy), dot(rows, sy)
    else:
        a, b, c, d = knot(ix, iy), knot(ix + 1, iy), knot(ix, iy + 1), knot(ix + 1, iy + 1)
        soft = lambda f: (f, ONE) if mode == 1 else (f * f * (3 - 2 * f), 6 * f * (1 - f))
        (tx, dx), (ty, dy) = soft(fx), soft(fy)
        low, high = a + tx * (b - a), c + tx * (d - c)
        value = low + ty * (high - low)
        gx, gy = (b - a) * dx + ty * ((d - c) * dx - (b - a) * dx), (high - low) * dy
    return (value,) + tuple(p[0][i] * gx + p[1][i] * gy for i in (1, 2))


def sine(s, k):
    a = s[0] * k
    return remap(s, F(math.sin(a)), k * F(math.cos(a)))


def octave(look, seed, layer, mode, turns, p, coarse):
    get = lambda q, key=0: read(seed ^ key, layer, mode, turns, q)
    if look in (4, 5, 6):
        low = scale(p[0], 0.65), scale(p[1], 0.65)
        a = get(low, 0xB5297A4D)
        if look == 6:
            phase = a[0] * 3.14159265
            u = remap(a, F(math.cos(phase)), -3.14159265 * F(math.sin(phase)))
            return get((add(p[0], u, 0.45), add(p[1], sine(a, F(3.14159265)), 0.45)))
        b = get(low, 0x68BC21EB)
        u, v = add(p[0], a, 0.8), add(p[1], b, 0.8)
        return get((add(u, coarse, 1.2), add(v, coarse, -0.7)) if look == 5 else (u, v))
    s = get(p)
    v = s[0]
    a, sign = abs(v), 1 if v > 0 else -1
    if look in (0, 7): return s
    if look == 1: return remap(s, 2 * v * v - 1, 4 * v)
    if look == 2: return remap(s, 2 * a - 1, F(2 * sign))
    if look == 3: return remap(s, 2 * root(a) - 1, sign / root(a))
    if look == 8: return get((scale(p[0], 0.28), add(p[1], s, 0.35)))
    if look == 9: return sine(add(s, coarse, 0.65), F(6.2831853))
    if look == 10:
        den = root(v * v + 0.025)
        return remap(s, v / den, 0.025 / (den * den * den))
    if look == 11: return remap(s, 1 - 0.5 * (1 - v) * (1 - v), 1 - v)
    if look == 12: return add(s, sine(s, F(12.5663706)), -0.07957747)
    if look == 13:
        d = get((scale(p[0], 2), scale(p[1], 2)))
        return (v * d[0], s[1] * d[0] + v * d[1], s[2] * d[0] + v * d[2])
    if look == 14:
        den = 1 + 12 * v * v
        return remap(s, 1 - 2 / den, 48 * v / (den * den))
    if look == 15:
        den = 1 + 80 * v * v
        return remap(s, 2 / den - 1, -320 * v / (den * den))
    return scale(sine(add(p[1], s, 0.33), F(12.5663706)), 0.45)


def grey(seed, look, mode, turns, x, y):
    cell = F(0.015625)
    p = transform(((F(x) * cell, cell, ZERO), (F(y) * cell, ZERO, cell)), axes(30, 117, 79, 12, -5))
    child = axes(20, 56, 56, 3, 57)
    amp, weight, out = ONE, ZERO, (ZERO, ZERO, ZERO)
    for i in range(5):
        s = octave(look, seed, i, mode, turns, p, out)
        amount = amp * min(4.5 - i, 1)
        weight = weight + amount
        k = amount / max(weight, ONE)
        if look == 7 and i > 0:
            k = amount if s[0] > out[0] else ZERO
        out = add(out, add(s, out, -1), k)
        p, amp = transform(p, child), amp * F(0.7)
    return [0.5 + 0.5 * out[0], 0.5 * out[1], 0.5 * out[2]]


# Largest difference allowed in the value and in the slopes. The wiggle has an
# amplitude of 20, and the grey sums five layers up to 170 cells from the origin.
names = "value2 value3 value4 perlin2 perlin3 perlin4 simplex2 simplex3 simplex4 worley2a worley2b"
names += " worley3a worley3b worley4a worley4b fractal3 curl3 tile"
limits = {name: (1.2e-6, 4e-6) for name in names.split()}
limits["wiggle"] = limits["grey"] = (2e-5, 5e-5)
worst = {}
for line in open(sys.argv[1] + "/out.txt"):
    name, i, *got = line.split()
    i, got = int(i), [number(g) for g in got]
    x, y, z, w = (F(((i * a + b) % c) / 4096 - 8) for a, b, c in
                  ((15831, 31, 65521), (52617, 137, 65519), (35713, 71, 65497), (8087, 19, 65479)))
    p = [x, y, z, w]
    if name[:-1] in ("value", "perlin", "simplex"):
        q = p[:int(name[-1])]
        want = simplex(i, q) if name[0] == "s" else rectilinear(i, q, name[0] == "p")
    elif name.startswith("worley"):
        if name[6] == "4" and i >= 40:
            continue
        want = worley(i, p[:int(name[6])])["ab".index(name[7])]
    elif name == "fractal3":
        want = fractal(i, p[:3], 6, i % 3, i // 3 % 3)
    elif name == "curl3":
        want = curl(i, p[:3])
    elif name == "wiggle":
        want = wiggle(i, 3.0, 20, 3, float(x))
    elif name == "tile":
        want = [value_tile(i, x, y, 5, 7), fbm_tile(i, x, y, 5, 7, 4), *worley_tile(i, x, y, 5, 7)]
    elif name == "grey":
        want = grey(i, i % 17, 1 + i // 17 % 3, float(w), x * 128, y * 128)
    want = [float(v) for v in want] + [0.0] * (len(got) - len(want))
    off = [abs(a - b) for a, b in zip(got, want)]
    top = worst.setdefault(name, [0.0, 0.0, 0])
    top[0], top[1], top[2] = max(top[0], off[0]), max(top[1], *off[1:]), top[2] + 1
for name, (value, slope, count) in worst.items():
    print(f"{name:9} value {value:.1e}  slopes {slope:.1e}  ({count} points)")
assert set(worst) == set(limits), set(limits) ^ set(worst)
for name, (value, slope, count) in worst.items():
    assert value <= limits[name][0] and slope <= limits[name][1], (name, value, slope)
