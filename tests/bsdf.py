"""Recompute tests/bsdf.vel's samples from upstream's formulas in src/linux/trace/bsdf.c."""
import functools
import math
import struct
import sys

ROWS = 28


def sat(x):
    return min(1.0, max(0.0, x))


def lerp(a, b, t):
    return a + (b - a) * t


def smith(z, a):
    return 2 * z / max(1e-7, z + math.sqrt((1 - z * z) * a * a + z * z))


def density(nv, hz, a):
    d = 1 / (math.pi * a * a * ((1 - hz * hz) / (a * a) + hz * hz) ** 2)
    return d * smith(nv, a) / (4 * max(1e-6, nv))


def fresnel(c, eta):
    t = math.sqrt(max(0.0, 1 - eta * eta * (1 - c * c)))
    if t <= 0:
        return 1.0
    return 0.5 * (((eta * c - t) / (eta * c + t)) ** 2 + ((eta * t - c) / (eta * t + c)) ** 2)


@functools.lru_cache(None)
def cell(j, i):
    """The share a white GGX lobe reflects, by midpoint quadrature over the microfacet normals."""
    a = max(0.0004, (j / (ROWS - 1)) ** 2)
    z = max(1e-4, (i / (ROWS - 1)) ** 2)
    x = math.sqrt(1 - z * z)
    plain = tail = 0.0
    # Substituting u = cos^2 weighted by the distribution keeps sharp lobes resolved.
    n, m = 160, 48
    for p in range(n):
        u = (p + 0.5) / n
        c2 = (1 - u) / (1 + (a * a - 1) * u)
        hz, hr = math.sqrt(c2), math.sqrt(1 - c2)
        for q in range(m):
            phi = math.pi * (q + 0.5) / m
            vh = x * hr * math.cos(phi) + z * hz
            lz = 2 * vh * hz - z
            if vh <= 0 or lz <= 0:
                continue
            w = smith(z, a) * smith(lz, a) * vh / (z * hz) / (n * m)
            plain += w
            tail += w * (1 - vh) ** 5
    return plain, tail


def energy(z, rough):
    x, y = math.sqrt(sat(z)) * (ROWS - 1), sat(rough) * (ROWS - 1)
    i, j = min(ROWS - 2, int(x)), min(ROWS - 2, int(y))
    out = []
    for c in range(2):
        a = lerp(cell(j, i)[c], cell(j, i + 1)[c], x - i)
        b = lerp(cell(j + 1, i)[c], cell(j + 1, i + 1)[c], x - i)
        out.append(lerp(a, b, y - j))
    return out


def evaluate(m, nv, nl, vd):
    base, (metal, rough, ior, coat, coat_rough, coat_ior) = m[:3], m[3:]
    r0 = lambda n: ((1 - n) / (1 + n)) ** 2
    alpha = rough ** 2
    if coat:
        alpha = math.sqrt(min(1, alpha ** 2 + 2 * coat * coat_rough ** 4))
    a = max(0.0004, alpha)
    f0d = min(1, lerp(r0(ior), r0(ior / coat_ior), coat))
    tail_d = sat(25 * f0d)
    tail = lerp(tail_d, 1, metal)
    f0 = [lerp(f0d, b, metal) for b in base]
    kd = [b * (1 - metal) for b in base]
    ex, ey = energy(nv, math.sqrt(alpha))
    share = lambda f, t: (1 + f * (1 - ex) / max(1e-4, ex)) * (f * ex + (1 - f) * t * ey)
    albedo = [share(f, tail) for f in f0]
    under = [sat(1 - share(f0d, tail_d))] * 3
    if 0 < metal < 1:
        under = [min(u, sat((1 - e) / (1 - metal))) for u, e in zip(under, albedo)]
    through, refl, boost_c, gloss = [1.0] * 3, 0.0, 1.0, max(0.0004, coat_rough ** 2)
    if coat:
        cx, cy = energy(nv, coat_rough)
        fc = fresnel(1, 1 / coat_ior)
        boost_c = 1 + fc * (1 - cx) / max(1e-4, cx)
        refl = sat(boost_c * (fc * cx + (1 - fc) * cy))
        n = coat_ior
        hemi = max(0, math.log((10893 * n - 1438.2) / (-774.4 * n * n + 10212 * n + 1)))
        kr, ks = 1 - (1 - hemi) / (n * n), fresnel(nv, 1 / n)
        for c in range(3):
            whole = sat(albedo[c] + under[c] * kd[c])
            k = kr + (ks - kr) * sat(albedo[c] / max(whole, 1e-6)) * (1 - alpha)
            through[c] = lerp(1, (1 - refl) * (1 - k) / max(1e-6, 1 - k * whole), coat)
    wc = coat * refl
    ws = max(t * e for t, e in zip(through, albedo))
    wd = max(t * u * k for t, u, k in zip(through, under, kd))
    bound = lambda x, lo, hi: max(lo, min(hi, x))
    pc = ps = 0.0
    if wc + ws + wd > 1e-6:
        pc = bound(wc / (wc + ws + wd), coat * lerp(0.25, 0.05, coat_rough), 0.95) if coat else 0
        if ws > 1e-6:
            ps = (1 - pc) * (1 if wd <= 1e-6 else bound(ws / (ws + wd), lerp(0.25, 0.05, math.sqrt(alpha)), 0.98))
    hz, vh = min(1, (nv + nl) / math.sqrt(2 + 2 * vd)), math.sqrt((1 + vd) / 2)
    pdf, spec = nl / math.pi * (1 - ps - pc), [0.0] * 3
    diffuse = [k * u * t * nl / math.pi for k, u, t in zip(kd, under, through)]
    if ps:
        p5 = (1 - vh) ** 5
        fd = f0d + (1 - f0d) * tail_d * p5
        diffuse = [k * min(1 - fd, u) * t * nl / math.pi for k, u, t in zip(kd, under, through)]
        d = density(nv, hz, a)
        pdf += ps * d
        for c in range(3):
            f = f0[c] + (1 - f0[c]) * tail * p5
            spec[c] = d * f * smith(nl, a) * (1 + f0[c] * (1 - ex) / max(1e-4, ex)) * through[c]
    if coat and (ps or pc):
        d = density(nv, hz, gloss)
        pdf += pc * d
        for c in range(3):
            spec[c] += d * coat * fresnel(vh, 1 / coat_ior) * smith(nl, gloss) * boost_c
    return diffuse + spec + [pdf]


def main():
    seen = 0
    for line in open(sys.argv[1] + "/out.txt"):
        if not line.startswith("eval "):
            continue
        x = [struct.unpack("<d", struct.pack("<Q", int(w)))[0] for w in line.split()[1:]]
        got, want = x[12:], evaluate(x[:9], *x[9:12])
        for name, g, w in zip(("dr", "dg", "db", "sr", "sg", "sb", "pdf"), got, want):
            # The two energy tables use different quadratures.
            if abs(g - w) > 0.006 * abs(w) + 2e-5:
                raise SystemExit(f"{name} of {x[:9]} at {x[9:12]}: got {g}, expected {w}")
        seen += 1
    if seen != 120:
        raise SystemExit(f"expected 120 evaluations, found {seen}")
    print("matched", seen, "evaluations")


main()
