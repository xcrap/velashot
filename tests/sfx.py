"""Rebuild every cue from direct formulas and compare it with the dumps.

Blood's own tests (sfx_tests.blood, cinema_ref_riser and sweep_f64_reference)
hold the stepped oscillators to 1e-6 of the direct formulas. The same limit
applies here."""
import math, re, shutil, struct, subprocess, sys, wave

stage = sys.argv[1]
tau, pi, sin, cos, exp = math.tau, math.pi, math.sin, math.cos, math.exp
MASK = (1 << 64) - 1
single = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
clamp = lambda x, a, b: max(a, min(b, x))


class Noise:
    def __init__(self):
        self.x = 0x9E3779B97F4A7C15

    def next(self):
        x = self.x
        x ^= (x << 13) & MASK
        x ^= x >> 7
        x ^= (x << 17) & MASK
        self.x = x
        return (x >> 11) / 2.0 ** 53 * 2 - 1


def ramp(u):
    return 0.0 if u <= 0 else 1.0 if u >= 1 else 0.5 - 0.5 * cos(pi * u)


def pan(p):
    a = (clamp(single(p), -1, 1) + 1) * pi / 4
    return cos(a), sin(a)


class Band:
    """RBJ band-pass, direct form I with coefficients that may change."""

    def __init__(self):
        self.x1 = self.x2 = self.y1 = self.y2 = 0.0

    def tune(self, rate, hz, q):
        w = tau * clamp(hz, 20.0, rate * 0.45) / rate
        a = sin(w) / (2 * q)
        self.c = a / (1 + a), -2 * cos(w) / (1 + a), (1 - a) / (1 + a)


class Moving(Band):
    """Transposed form II, whose state matters once coefficients move."""

    def step(self, x):
        b, a1, a2 = self.c
        y = b * x + self.x1
        self.x1 = -a1 * y + self.x2
        self.x2 = -b * x - a2 * y
        return y


WOOD = ((1, 2.756, 5.404, 8.933, 13.344, 18.64, 24.80, 31.90), (1, .58, .34, .22, .14, .10, .075, .055),
        (1, 1.9, 3.2, 5, 7.2, 9.8, 13, 16.5), 9600, .24)
GLASS = ((1, 2.32, 3.87, 5.71, 7.89, 10.42, 13.18, 16.35), (1, .72, .50, .36, .26, .19, .135, .095),
         (1, 1.3, 1.75, 2.3, 3, 3.9, 5, 6.4), 11200, .30)
METAL = ((1, 1.59, 2.14, 2.92, 4.16, 6.28, 9.47, 13.82), (.95, .80, .65, .52, .40, .30, .22, .16),
         (1, 1.25, 1.55, 1.95, 2.5, 3.2, 4.1, 5.3), 10800, .34)
FELT = ((1, 1.86, 3.12, 4.78, 6.95, 9.80, 13.40, 17.80), (1, .42, .20, .11, .06, .038, .025, .018),
        (1, 2.6, 5, 8.2, 12, 16.5, 21, 26), 8600, .10)


def strike(out, start, surface, hz, ms, bright, where, gain, noise, rate=48000):
    ratios, amps, decays, center, air = surface
    want = int(ms * rate / 1000 + 0.5)
    count = min(want, len(out[0]) - start)
    # The driving signal, then each mode as its own recursion.
    size = max(4, int(0.0006 * rate + 0.5))
    band = Moving()
    band.tune(rate, clamp(center * (0.78 + 0.32 * bright), 1800, rate * 0.44), 0.72)
    push, hiss = [], []
    for i in range(count):
        u = (i + 0.5) / size
        n = noise.next() * (0.5 - 0.5 * cos(tau * u)) if i < size else 0.0
        push.append(sin(pi * u) * 1.45 / size if i < size else 0.0)
        hiss.append(band.step(n) if i < size + 24 else 0.0)
    drive = (0.45 + 0.75 * bright) / math.sqrt(size)
    level = [a * (0.45 + 0.85 * bright) ** (0.45 * k) if hz * r < rate * 0.45 else 0.0
             for k, (r, a) in enumerate(zip(ratios, amps))]
    norm = 1 / max(sum(level) * 0.55, 1)
    sums = [0.0] * count, [0.0] * count
    for k in range(8):
        if not level[k]:
            continue
        w = tau * hz * ratios[k] / rate
        tail = max(ms / 1000 / 6.90775527898, 0.001) / decays[k]
        r = min(exp(-1 / max(tail * rate, 1)), 0.99992)
        a1, a2, g = 2 * r * cos(w), -r * r, level[k] * norm * sin(w)
        y1 = y2 = 0.0
        into = sums[k & 1]
        for i in range(count):
            y1, y2 = a1 * y1 + a2 * y2 + g * (push[i] + hiss[i] * drive), y1
            into[i] += y1
    fade = min(want, max(16, want // 40))
    left, right = pan(where)
    direct = air * (0.35 + 0.95 * bright)
    for i in range(count):
        g = gain * (0.5 - 0.5 * cos(pi * (want - 1 - i) / fade) if want - 1 - i < fade else 1.0)
        e, o, n = sums[0][i], sums[1][i], hiss[i] * direct
        out[0][start + i] += (0.53 * e + 0.47 * o + n) * g * left
        out[1][start + i] += (0.47 * e + 0.53 * o + n) * g * right


def blank(frames):
    return [0.0] * frames, [0.0] * frames


def place(out, cue, start, db):
    g = 10 ** (db / 20) / max(max(map(abs, side)) for side in cue)
    for side, source in zip(out, cue):
        for i, v in enumerate(source[:len(side) - start]):
            side[start + i] += v * g


def tick(out, hit, hz, where, db):
    cue, noise = blank(14400), Noise()
    strike(cue, 0, GLASS, hz, 240, 0.4, where, 0.6, noise)
    strike(cue, 0, WOOD, hz / 2, 60, 0.5, where, 0.4, noise)
    left, right = pan(where)
    for i in range(10560):
        t = i / 48000
        s = sin(tau * hz * t) * ramp(t / 0.001) * exp(-t / 0.018) * ramp((10560 - i) / 1440) * 0.7
        cue[0][i] += s * left
        cue[1][i] += s * right
    place(out, cue, hit, db)


def riser(out, hit, count, db, rate=48000):
    cue, noise, phase = blank(count), Noise(), 0.0
    bands = [Moving() for _ in range(4)]
    for i in range(count):
        u = i / count
        if i % 16 == 0:
            hz = 380 * (7200 / 380) ** u
            for k, b in enumerate(bands):
                b.tune(rate, clamp(hz * 2.2, 200, rate * 0.44) if k & 1 else hz, 0.9 if k & 1 else 1.4)
        nl = noise.next()
        nr = 0.6 * nl + 0.8 * noise.next()
        phase += tau * 36 * 2 ** u / rate
        env = (exp(4.6 * u) - 1) / (exp(4.6) - 1) * ramp((count - i) / (0.0035 * rate))
        low = 0.22 * sin(phase)
        cue[0][i] = (bands[0].step(nl) + 0.35 * bands[1].step(nl) + low) * env
        cue[1][i] = (bands[2].step(nr) + 0.35 * bands[3].step(nr) + low) * env
    place(out, cue, hit - count, db)


def impact(out, hit, db):
    cue, noise, phase = blank(20160), Noise(), 0.0
    for i in range(6480):
        t = i / 48000
        env = ramp(t / 0.002) * exp(-t / 0.06) * ramp((6480 - i) / 1200)
        s = math.tanh(1.6 * sin(phase) * env) / math.tanh(1.6)
        phase += tau * (36 + 56 * exp(-t / 0.028)) / 48000
        cue[0][960 + i] = cue[1][960 + i] = s
    strike(cue, 960, FELT, 165, 68, 0.55, 0, 0.95, noise)
    strike(cue, 960, WOOD, 280, 48, 0.78, 0, 0.65, noise)
    strike(cue, 960, METAL, 2100, 18, 0.92, 0, 0.38, noise)
    place(out, [side[960:] for side in cue], hit, db)


def whoosh(out, start, count, f0, f1, p0, p1, gain):
    noise, low, band, damp = Noise(), 0.0, 0.0, 1 / 2.2
    for i in range(count):
        u = i / count
        f = 2 * sin(pi * min(f0 * (f1 / f0) ** u, 0.22 * 48000) / 48000)
        high = noise.next() - low - damp * band
        band += f * high
        low += f * band
        left, right = pan(p0 + (p1 - p0) * u)
        out[0][start + i] = band * sin(pi * u) ** 1.5 * gain * left
        out[1][start + i] = band * sin(pi * u) ** 1.5 * gain * right


def chime(out, start, hz, count, octave, where, gain):
    for side, detune, g in zip(out, (-0.35, 0.35), pan(where)):
        for i in range(count):
            t, u = i / 48000, i / count
            side[start + i] = gain * g * ramp(t / 0.0055) * (
                sin(tau * (hz + detune) * t) * exp(-5.2 * u) * (1 - u * u)
                + sin(tau * 2 * hz * t) * exp(-9.5 * u) * (1 - u) * octave)


def compare(name, want):
    raw = open("%s/%s.bin" % (stage, name), "rb").read()
    got = struct.unpack("<%dd" % (len(raw) // 8), raw)
    assert len(got) == 2 * len(want[0]), (name, len(got))
    assert all(single(v) == v for v in got[:20000]), name + " holds values that are not f32"
    error = max(abs(got[2 * i + c] - want[c][i]) for c in (0, 1) for i in range(len(want[0])))
    peak = max(map(abs, got))
    print("%-7s peak %.4f, error %.1e" % (name, peak, error))
    assert peak > 0.02 and error < 1e-6, (name, peak, error)
    return got



# ---- Families ported later ----

def later():
    def cue(seconds):
        return blank(int(seconds * 48000 + 0.5))

    def both(out, i, value, sides):
        out[0][i] += value * sides[0]
        out[1][i] += value * sides[1]

    out, noise, phase = cue(0.4), Noise(), 0.0
    for i in range(16800):
        u, t = i / 16800, i / 48000
        phase += tau * 880 * (0.8 + 0.2 * exp(-9 * u)) / 48000
        s = sin(phase) * min(t / 0.0012, 1) * exp(-6.8 * u) * (1 - u)
        if i < 86.4:
            s += noise.next() * sin(pi * i / 86.4) ** 2 * 0.4
        both(out, 480 + i, s * 0.45, pan(0.5))
    compare("tap", out)

    out, noise, low, band = cue(0.6), Noise(), 0.0, 0.0
    for i in range(24000):
        u = i / 24000
        f = 2 * sin(pi * min(400 * 10 ** u, 0.22 * 48000) / 48000)
        band += f * (noise.next() - low - 0.4 * band)
        low += f * band
        both(out, 480 + i, band * sin(pi * u) ** 1.5 * 0.35, pan(-0.6 + 1.2 * u))
    compare("sweep", out)

    out, phase = cue(0.6), 0.0
    for i in range(24000):
        u = i / 24000
        phase += tau * 220 * 4 ** (u * u * (3 - 2 * u)) / 48000
        both(out, 480 + i, (sin(phase) + 0.18 * sin(2 * phase)) * sin(pi * u) ** 2 * 0.35, pan(-0.4 + 0.8 * u))
    compare("glide", out)

    out, phase = cue(0.6), 0.0
    for i in range(19200):
        u, t = i / 19200, i / 48000
        phase += tau * (42 + 118 * exp(-8 * u)) / 48000
        both(out, 480 + i, sin(phase) * min(t / 0.0025, 1) * exp(-5.8 * u) * (1 - u) * 0.5 * 0.70710678, (1, 1))
    compare("sub", out)

    out, noise, low, band = cue(0.2), Noise(), 0.0, 0.0
    f = 2 * sin(pi * 1800 / 48000)
    for i in range(5760):
        u = i / 5760
        band += f * (noise.next() - low - 0.45 * band)
        low += f * band
        both(out, 480 + i, band * min(u / 0.15, 1) * (1 - u) ** 2 * 0.6, pan(0.2))
    compare("brush", out)

    out, noise, slip = cue(0.4), Noise(), 0.0
    bands = [Moving() for _ in range(4)]
    for i in range(14400):
        u = i / 14400
        if i % 16 == 0:
            hz = 800 * 3.5 ** (u * u * (3 - 2 * u))
            for k, b in enumerate(bands):
                b.tune(48000, hz * 2.35 if k & 1 else hz, 1.5 if k & 1 else 2.2)
        nl = noise.next()
        nr = 0.65 * nl + 0.76 * noise.next()
        slip += tau * 55 / 48000 * (noise.next() - slip)
        env = ramp(u / 0.08) * ramp((1 - u) / 0.16) * (0.78 + 0.42 * clamp(slip * 3.2, -0.5, 0.75)) * 0.4
        left, right = pan(-0.4 + 0.8 * u)
        out[0][480 + i] = (bands[0].step(nl) + 0.42 * bands[1].step(nl)) * env * left
        out[1][480 + i] = (bands[2].step(nr) + 0.42 * bands[3].step(nr)) * env * right
    compare("friction", out)

    out, noise = cue(0.3), Noise()
    for k in range(5):
        u, jitter = k / 4, noise.next() * 18
        at = 480 + int(160 * u ** 1.7 * 48 + 0.5)
        where = 0.14 if k & 1 else 0.06
        if k == 4:
            strike(out, at, WOOD, 338, 58, 0.78, where, 0.45 * 1.15, noise)
        else:
            strike(out, at, WOOD, 445 - 52 * u + jitter, 28 + 10 * u, 0.62 + 0.14 * (1 - u), where,
                   0.45 * (0.64 + 0.24 * u), noise)
    compare("clack", out)

    wave_at = lambda hz, t: sin(tau * hz * t)

    def bronze(t):
        body = 0.51 * wave_at(97.6, t) + 0.28 * wave_at(142.8, t) + 0.15 * wave_at(207.3, t)
        air = (0.095 * wave_at(293.8, t) + 0.052 * wave_at(438.6, t) + 0.024 * wave_at(713, t)
               + 0.013 * wave_at(1058, t))
        ring = ramp(t / 0.083) * exp(-0.73 * t) * ramp((5.5 - t) / 1.05)
        mid = body + air * exp(-1.27 * t)
        return ring * (mid + 0.2 * wave_at(145.1, t)), ring * (mid + 0.2 * wave_at(144.3, t))

    out = cue(2)
    for i in range(96000):
        l, r = bronze(i / 48000)
        out[0][i], out[1][i] = 0.8 * l, 0.8 * r
    compare("gong", out)

    out, bow = cue(2), 0.0
    for i in range(96000):
        t = i / 48000
        dt = t - 0.35
        open_, tail = ramp(t / 0.35), ramp((1.82 - t) / 0.8)
        rise = open_ * ramp((0.58 - dt) / 0.77)
        g = 0.8 * tail * ramp(t / 0.8) * (0.73 + 0.25 * open_ - 0.32 * ramp(dt / 0.85))
        root = (0.52 * wave_at(32.7, t) + 0.51 * wave_at(65.4, t) + 0.28 * wave_at(49, t)
                + 0.115 * rise * wave_at(69.296, t))
        upper = 0.31 * wave_at(130.8, t) + 0.15 * wave_at(196.2, t) + 0.08 * wave_at(261.6, t) + 0.042 * wave_at(327, t)
        bow += (1 - exp(-tau * (115 + 245 * rise) / 48000)) * (upper - bow)
        bass = g * (root + bow * (0.88 + 0.12 * wave_at(0.19, t)))
        width = g * 0.062 * (wave_at(130.53, t) - wave_at(131.07, t))
        l = r = drop = 0.0
        if dt > 0:
            l, r = bronze(dt)
            drop = 0.6 * ramp(dt / 0.078) * exp(-1.41 * dt) * tail * wave_at(32.7, t + 0.033 * (1 - exp(-9 * dt)))
        out[0][i] = bass + width + 0.5 * tail * l + drop
        out[1][i] = bass - width + 0.5 * tail * r + drop
    compare("swell", out)


later()

out = blank(72000)
riser(out, 72000, 72000, -12)
compare("riser", out)
out = blank(480)
riser(out, 480, 480, -12, 8000)
compare("slow", out)
out = blank(72000)
impact(out, 24000, -6)
compare("impact", out)
out = blank(28800)
whoosh(out, 480, 24000, 400, 4000, -0.6, 0.6, 0.3)
compare("whoosh", out)
out = blank(28800)
chime(out, 480, 523.25, 26400, 0.16, -0.2, 0.45)
compare("chime", out)
out, noise = blank(9600), Noise()
strike(out, 480, METAL, 1620, 18, 0.92, 0.2, 0.45 * 0.90, noise)
strike(out, 480, WOOD, 480, 16, 0.55, 0.2, 0.45 * 0.38, noise)
strike(out, 480 + 2496, METAL, 2180, 14, 0.96, 0.2, 0.45 * 0.58, noise)
compare("click", out)
out = blank(120000)
tick(out, 24000, 440, -0.36, -18)
riser(out, 72000, 13440, -24)
tick(out, 72000, 660, 0.36, -10)
compare("relay", out)

# The finished file: each tick starts within a millisecond of its beat, louder
# on the side it is panned to.
with wave.open(stage + "/relay.wav") as f:
    assert f.getparams()[:4] == (2, 2, 48000, 120000), f.getparams()
    pcm = struct.unpack("<240000h", f.readframes(120000))
top = [max(abs(pcm[2 * i]), abs(pcm[2 * i + 1])) for i in range(120000)]
for beat, side in ((24000, 0), (72000, 1)):
    loud = max(top[beat:beat + 2400])
    assert max(top[beat - 48:beat]) < 0.1 * loud, "the tick on frame %d is early" % beat
    onset = next(i for i in range(beat, beat + 4800) if top[i] >= 0.1 * loud)
    print("tick on %d starts %.2f ms late" % (beat, (onset - beat) / 48))
    assert onset - beat <= 48, onset - beat
    power = [sum(v * v for v in pcm[2 * beat + c:2 * beat + 4800:2]) for c in (0, 1)]
    ratio = power[side] / power[1 - side]
    # Constant power at 0.36 is tan(1.36 / 4 * pi) squared, about 3.3.
    assert 2.5 < ratio < 4.2, ratio

lufs, peak = map(float, open(stage + "/out.txt").read().split()[1:])
print("relay %.4f LUFS, %.4f dBTP" % (lufs, peak))
if shutil.which("ffmpeg"):
    log = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", stage + "/relay.wav", "-af", "ebur128=peak=true",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    summary = log[log.rindex("Summary:"):]
    assert abs(float(re.search(r"I:\s+(\S+) LUFS", summary)[1]) + 21.5) <= 0.1
    assert float(re.search(r"Peak:\s+(\S+) dBFS", summary)[1]) <= -2.5
    print("ffmpeg agrees")
