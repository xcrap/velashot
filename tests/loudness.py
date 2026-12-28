"""Measure the files written by loudness.vel with a meter written from the text
of ITU-R BS.1770-4 and, when it is installed, with ffmpeg's ebur128 filter."""
import math, re, shutil, struct, subprocess, sys, wave

stage = sys.argv[1]


def biquad(x, b, a):
    """Direct form I, unlike the transposed form in the package."""
    x1 = x2 = y1 = y2 = 0.0
    for v in x:
        y = b[0] * v + b[1] * x1 + b[2] * x2 - a[0] * y1 - a[1] * y2
        x1, x2, y1, y2 = v, x1, y, y1
        yield y


def curve(rate):
    """The two filters of the K curve. 48 kHz is tabulated in the standard."""
    if rate == 48000:
        return (((1.53512485958697, -2.69169618940638, 1.19839281085285), (-1.69065929318241, 0.73248077421585)),
                ((1.0, -2.0, 1.0), (-1.99004745483398, 0.99007225036621)))
    out = []
    for f0, q, gain in ((1681.974450955533, 0.7071752369554196, 3.999843853973347),
                        (38.13547087602444, 0.5003270373238773, None)):
        k = math.tan(math.pi * f0 / rate)
        a0 = 1 + k / q + k * k
        if gain:
            vh = 10 ** (gain / 20)
            vb = vh ** 0.4996667741545416
            b = ((vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0)
        else:
            b = (1 / a0, -2 / a0, 1 / a0)
        out.append((b, (2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0)))
    return out


def loudness(channels, rate):
    power = [0.0] * len(channels[0])
    for x in channels:
        for b, a in curve(rate):
            x = biquad(x, b, a)
        for i, v in enumerate(x):
            power[i] += v * v
    total = [0.0]
    for p in power:
        total.append(total[-1] + p)
    size, step = rate * 4 // 10, rate // 10
    blocks = [(total[i + size] - total[i]) / size for i in range(0, len(power) - size + 1, step)]
    lufs = lambda z: -0.691 + 10 * math.log10(z) if z > 0 else -math.inf
    mean = lambda z: sum(z) / len(z)
    loud = [z for z in blocks if lufs(z) > -70]
    gate = lufs(mean(loud)) - 10
    return lufs(mean([z for z in loud if lufs(z) > gate]))


seen = 0
for line in open(stage + "/out.txt"):
    name, got, peak = line.split()
    got, peak = float(got), float(peak)
    path = "%s/%s.wav" % (stage, name)
    with wave.open(path) as f:
        rate, frames = f.getframerate(), f.getnframes()
        data = struct.unpack("<%dh" % (2 * frames), f.readframes(frames))
    if name != "gates":  # 25 s of audio is left to ffmpeg
        want = loudness([[v / 32767 for v in data[c::2]] for c in (0, 1)], rate)
        assert abs(got - want) < 0.005, (name, got, want)
    if shutil.which("ffmpeg"):
        log = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-af", "ebur128=peak=true",
                              "-f", "null", "-"], capture_output=True, text=True).stderr
        summary = log[log.rindex("Summary:"):]
        # ffmpeg prints one decimal.
        want = float(re.search(r"I:\s+(\S+) LUFS", summary)[1])
        assert abs(got - want) <= 0.1 + 0.05, (name, "ffmpeg", got, want)
        want = float(re.search(r"Peak:\s+(\S+) dBFS", summary)[1])
        assert abs(peak - want) <= 0.2 + 0.05, (name, "ffmpeg peak", peak, want)
        print(name, "ffmpeg agrees")
    print(name, round(got, 3), "LUFS", round(peak, 3), "dBTP")
    seen += 1
assert seen == 6, seen
