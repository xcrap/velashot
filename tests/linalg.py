"""Check packages/linalg's fractions and linear systems against Python's fractions."""
import math, struct, sys
from fractions import Fraction

TOP = 2 ** 63


def shown(make):
    """What the package prints for a fraction: its text, or why there is none."""
    try:
        f = make()
    except ZeroDivisionError:
        return "division by zero"
    return str(f) if -TOP <= f.numerator < TOP and f.denominator < TOP else "overflow"


def limited(a, limit):
    # Python breaks a tie away from zero below zero. Upstream mirrors positive values.
    return abs(a).limit_denominator(limit) * (-1 if a < 0 else 1)


def exact(rows, right):
    """Gauss and Jordan on fractions. Returns the solution and the determinant."""
    n, det = len(rows), Fraction(1)
    m = [[Fraction(v) for v in row] + [Fraction(b)] for row, b in zip(rows, right)]
    for k in range(n):
        p = next(i for i in range(k, n) if m[i][k] != 0)
        if p != k:
            m[k], m[p], det = m[p], m[k], -det
        det *= m[k][k]
        m[k] = [v / m[k][k] for v in m[k]]
        for i in range(n):
            if i != k:
                m[i] = [v - m[i][k] * w for v, w in zip(m[i], m[k])]
    return [row[n] for row in m], det


def number(bits):
    return struct.unpack("<d", struct.pack("<Q", int(bits)))[0]


ratios = systems = overflows = 0
for line in open(sys.argv[1] + "/out.txt"):
    if line.startswith("ratio;"):
        a, b, limit, *got = line.strip().split(";")[1:]
        a, b, limit = Fraction(a), Fraction(b), int(limit)
        want = [shown(lambda: a + b), shown(lambda: a - b), shown(lambda: a * b), shown(lambda: a / b)]
        want += [str((a > b) - (a < b)), str(math.floor(a)), str(math.ceil(a)), str(round(a)), shown(lambda: limited(a, limit))]
        assert got == want, (line, want)
        overflows += want.count("overflow")
        ratios += 1
    if line.startswith("solve "):
        words = line.split()[1:]
        n = math.isqrt(len(words)) - 1
        assert (n + 1) ** 2 == len(words), len(words)
        values = [int(float(w)) for w in words[:n * n + n]]
        x, det = exact([values[i * n:i * n + n] for i in range(n)], values[n * n:])
        for bits, want in zip(words[n * n + n:], x):
            assert abs(number(bits) - want) <= 1e-11 * (1 + abs(want)), (n, number(bits), float(want))
        assert abs(number(words[-1]) - det) <= 1e-11 * abs(det), (n, float(det))
        systems += 1
assert ratios > 550 and overflows > 100 and systems == 12, (ratios, overflows, systems)
