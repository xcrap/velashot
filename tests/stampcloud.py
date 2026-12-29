"""tests/stampcloud.vel's clouds from the kernels in src/shading/stamps/shader_cumulus.blood.

Every voxel and every step is worked out, without the shortcuts of the package.
"""
import functools
import math
import struct
import sys

M, floor, exp = 0xFFFFFFFF, math.floor, math.exp
sat = lambda x: max(0.0, min(1.0, x))
clamp = lambda x, a, b: max(a, min(b, x))
fract = lambda x: x - floor(x)
mix = lambda a, b, t: a + (b - a) * t
real = lambda word: struct.unpack("<d", struct.pack("<Q", int(word)))[0]
SIZE = (10, 6, 8)


def step(a, b, x):
    t = sat((x - a) / (b - a))
    return t * t * (3 - 2 * t)


mist = lambda d: step(-0.08, 0.23, d)
unit = lambda v: [x / math.sqrt(sum(y * y for y in v)) for x in v]
dot = lambda a, b: sum(x * y for x, y in zip(a, b))
cross = lambda a, b: [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


@functools.lru_cache(None)
def lattice(i):
    h = (i ^ i >> 16) * 0x7FEB352D & M
    h = (h ^ h >> 15) * 0x846CA68B & M
    return ((h ^ h >> 16) >> 8) * 2 ** -23 - 1


def grain(p):
    i = [floor(v) for v in p]
    f = [(v - n) ** 2 * (3 - 2 * (v - n)) for v, n in zip(p, i)]
    at = lambda x, y, z: lattice(i[0] + x + 1319 * (i[1] + y) + 195017 * (i[2] + z) & M)
    row = lambda y: mix(mix(at(0, y, 0), at(0, y, 1), f[2]), mix(at(1, y, 0), at(1, y, 1), f[2]), f[0])
    return mix(row(0), row(1), f[1])


octave = lambda q: [2.1 * (0.8 * q[1] + 0.6 * q[2]) + 7.21, 2.1 * (0.6 * q[1] - 0.8 * q[2]) + 7.21, 2.1 * q[0] + 7.21]
LOBES = [((0, -1.14, 0), (4.45, 1.12, 3.16)), ((-0.66, 0.1, -0.42), (1.87, 2.17, 1.6)), ((-2.02, 0.02, 0.47), (1.29, 1.46, 1.28)),
         ((0.65, -0.21, 0.89), (1.49, 1.36, 1.55)), ((2.38, -0.3, -0.47), (1.43, 1.29, 1.58))]


def body(p):
    d = None
    for centre, radii in LOBES:
        e = (1 - math.sqrt(sum(((a - b) / r) ** 2 for a, b, r in zip(p, centre, radii)))) * min(radii)
        d = e if d is None else max(d, e) + max(0, 0.44 - abs(d - e)) ** 2 / 0.44 * 0.25
    return min(d, p[1] + 1.82)


class Bank:
    def __init__(self, n, sigma, erosion, wind, sun, bounce, seed, t):
        self.size, self.down = (160 // n, 96 // n, 128 // n), n.bit_length() - 1
        self.sigma, self.erosion, self.t, self.sun, self.bounce, self.seed = sigma, 0.095 * erosion, t * wind, unit(sun), bounce, seed
        self.cells = {}

    def pattern(self, p):
        s, t = self.seed, self.t
        return [p[0] + (s & 255) * 0.81 - t * (1 + 0.18 * p[1]), p[1] + (s >> 8 & 255) * 0.81 - 0.31 * t, p[2] + (s >> 16 & 255) * 0.81 - 0.06 * t]

    def middle(self, v):
        return [((a + 0.5) / n - 0.5) * s for a, n, s in zip(v, self.size, SIZE)]

    def keep(self, name, v, make):
        key = (name, v)
        if key not in self.cells:
            self.cells[key] = make(v)
        return self.cells[key]

    def shape(self, v):
        p = self.middle(v)
        q = self.pattern(p)
        warp = [grain([a * 0.81 for a in q]), grain([a * 0.87 + 9 for a in q]), grain([a * 0.83 - 4 for a in q])]
        d = body([a + 0.36 * b for a, b in zip(p, warp)])
        r, scale = [a * 1.43 + 0.43 * b for a, b in zip(q, warp)], 0.63
        for _ in range(4):
            d, r, scale = d + scale * (0.33 - abs(grain(r))), octave(r), scale * 0.55
        return min(min(1 - abs(p[0]) * 0.2, 1 - abs(p[1]) / 3, 1 - abs(p[2]) * 0.25) * 3.3 - 0.27, d)

    d = lambda self, v: self.keep("d", v, self.shape)

    def level(self, name, make, k):
        """A voxel of level k of a grid, by averages of eight."""
        if k == 0:
            return make
        below = self.level(name, make, k - 1)
        return lambda v: self.keep((name, k), v, lambda v: sum(below((v[0] * 2 + i % 2, v[1] * 2 + i // 2 % 2, v[2] * 2 + i // 4)) for i in range(8)) / 8)

    def tap(self, name, make, p, k):
        size = [n >> k for n in self.size]
        x = [(a / s + 0.5) * n - 0.5 for a, s, n in zip(p, SIZE, size)]
        i, read, out = [floor(a) for a in x], self.level(name, make, k), 0
        for c in range(8):
            v = (i[0] + c % 2, i[1] + c // 2 % 2, i[2] + c // 4)
            if all(0 <= a < n for a, n in zip(v, size)):
                w = 1
                for a, b in zip(x, v):
                    w *= 1 - abs(a - b)
                if w:
                    out += w * read(v)
        return out

    def sample(self, name, make, p, lod):
        lod = max(lod - self.down, 0)
        k = floor(lod)
        a = self.tap(name, make, p, k)
        return a if lod == k else mix(a, self.tap(name, make, p, k + 1), lod - k)

    def mass(self, p, lod):
        return self.sample("m", lambda v: mist(self.d(v)), p, lod)

    def light(self, v):
        p, offset, ds, tau = self.middle(v), 0, 0.065, 0
        for _ in range(18):
            if tau >= 32:
                break
            tau += self.sigma * ds * self.mass([a + b * (offset + 0.5 * ds) for a, b in zip(p, self.sun)], max(0, math.log2(ds * 9)))
            offset, ds = offset + ds, ds * 1.235
        cover = [sum(0.11 * 2 ** j * self.mass([p[0], p[1] + s * 0.11 * 2 ** j, p[2]], j) for j in range(5)) for s in (1, -1)]
        return tau, exp(-0.5 * self.sigma * cover[0]), exp(-0.5 * self.sigma * cover[1]), self.mass(p, 1) * exp(-0.28 * tau)

    def lit(self, i):
        return lambda v: self.keep("l", v, self.light)[i]


def phase(c, g):
    return (1 - g * g) * max(0.002, 1 + g * g - 2 * g * c) ** -1.5


def view(bank, gx, gy, w, h, eye, target, fov, mode):
    fwd = unit([a - b for a, b in zip(target, eye)])
    right = unit(cross(fwd, (0, 1, 0) if abs(fwd[1]) < 0.999 else (0, 0, 1)))
    up, k = cross(right, fwd), 2 * math.tan(math.radians(fov / 2)) / h
    ex, ey = (gx + 0.5 - w / 2) * k, -(gy + 0.5 - h / 2) * k
    ray = unit([f + ex * r + ey * u for f, r, u in zip(fwd, right, up)])
    mu = clamp(dot(ray, bank.sun), -1, 1)
    s = step(0.02, 0.46, bank.sun[1])
    key = [1, mix(0.34, 0.945, s), mix(0.098, 0.88, s)]
    lo, hi = 0, 1e9
    for o, d, size in zip(eye, ray, SIZE):
        inv = math.copysign(1 / max(abs(d), 1e-7), d)
        a, b = (-size / 2 - o) * inv, (size / 2 - o) * inv
        lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
    stride, offset = max(0.036, (hi - lo) / 288), fract(52.982 * fract(0.06711056 * gx + 0.00583715 * gy))
    beam = 0.21 * phase(mu, 0.72) + 0.032 * phase(mu, 0.925) + 0.072 * phase(mu, -0.24)
    left, total = 1, [0, 0, 0]
    for j in range(288):
        t = lo + j * stride
        if left <= 0.002 or t >= hi:
            break
        ds = min(stride, hi - t)
        p = [o + d * (t + offset * ds) for o, d in zip(eye, ray)]
        d = bank.tap("d", bank.d, p, 0)
        if d < -0.08 - 1.5 * bank.erosion:
            continue
        if d < 0.23 + 1.5 * bank.erosion:
            q = [a * 16 for a in bank.pattern(p)]
            d += bank.erosion * (grain(q) + 0.5 * grain(octave(q)))
        rho = mist(d)
        if rho == 0:
            continue
        tau, above, below = (bank.tap("l%d" % i, bank.lit(i), p, 0) for i in range(3))
        source = [c * beam * exp(-tau) for c in key]
        if mode == "beauty":
            many = 0.43 * exp(-0.3 * tau) + 0.17 * exp(-0.075 * tau) + 0.52 * bank.sample("l3", bank.lit(3), p, 2.7)
            source = [a + bank.bounce * (c * many + u * above + v * below) for a, c, u, v in zip(source, key, (0.074, 0.13, 0.245), (0.08, 0.059, 0.056))]
        taken = left * (1 - exp(-bank.sigma * rho * ds))
        total = [a + taken * b for a, b in zip(total, source)]
        left -= taken
    a, rise = 1 - mu, 1 - exp(-5.6 * max(0, ray[1]))
    for c, near, far, high in zip(range(3), (0.18, 0.215, 0.28), (0.42, 0.305, 0.215), (0.013, 0.055, 0.184)):
        total[c] += left * (mix(mix(near, far, max(mu, 0)), high, rise) + key[c] * (0.009 / (a + 0.004) + 68 * exp(-33500 * a)))
    return total


pictures = {}
for line in open(sys.argv[1] + "/out.txt"):
    name, *words = line.split()
    pictures.setdefault(name, []).append(words)
bank = Bank(8, 5.4, 1.2, 0.4, (0.6, 0.5, 0.7), 0.9, 70017, 3)
for name, eye, target, fov in (("beauty", (5, 1, 9), (0, -0.3, 0), 45), ("direct", (2.9, -1.2, 0.9), (2.9, 5, 0.9), 80)):
    worst = seen = 0
    low, high = 1e9, 0
    for y in range(27):
        for x in range(y % 2, 48, 2):
            want = view(bank, x, y, 48, 27, eye, target, fov, name)
            worst = max([worst] + [abs(real(a) - b) for a, b in zip(pictures[name][y][x * 3:], want)])
            seen += 1
            low, high = min(low, want[1]), max(high, want[1])
    print("stampcloud %-6s off by at most %.1e over %d rays of light %.3f to %.3f" % (name, worst, seen, low, high))
    assert worst < 1e-9 and high > 2 * low, name
bank, words = Bank(2, 5.4, 1, 0.025, (0.25, 0.2, -1), 1, 17, 0), pictures["voxels"][0]
worst = [0, 0]
shown = dim = 0
for i in range(0, len(words), 5):
    n = int(words[i])
    v = (n % 80, n // 80 % 48, n // 80 // 48)
    d, m = real(words[i + 1]), real(words[i + 2])
    true = bank.d(v)
    if d != true and true < -0.2225 and d < -0.2225:
        assert m == 0 and d > true - 1e-9
        dim += 1
        continue
    shown += 1
    worst[0] = max(worst[0], abs(d - true), abs(m - mist(true)))
    if real(words[i + 4]) > 0 and shown % 12 == 0:
        tau, above = bank.lit(0)(v), bank.lit(1)(v)
        worst[1] = max(worst[1], abs(real(words[i + 3]) - tau), abs(real(words[i + 4]) - above))
print("stampcloud voxels off by at most %.1e, light %.1e; %d shown and %d skipped" % (*worst, shown, dim))
assert worst[0] < 1e-9 and worst[1] < 1e-9 and shown > 60 and dim > 30
