"""Measure every voice on its own: level, spectrum, decay, silence before the
onset, and clicks. The numbers say nothing about how a voice sounds."""
import array, cmath, glob, math, os, struct, sys

stage = sys.argv[1]
START, RATE, SIZE = 4800, 48000, 8192


def load(path):
    raw = open(path, "rb").read()
    at, data = 12, None
    while at + 8 <= len(raw):
        size = struct.unpack("<I", raw[at + 4:at + 8])[0]
        if raw[at:at + 4] == b"data":
            data = array.array("f", raw[at + 8:at + 8 + size])
        at += 8 + size + (size & 1)
    return data[0::2], data[1::2]


TURN = [cmath.exp(-2j * math.pi * i / SIZE) for i in range(SIZE // 2)]
WINDOW = [0.5 - 0.5 * math.cos(2 * math.pi * i / SIZE) for i in range(SIZE)]


def fft(x):
    n = len(x)
    if n == 1:
        return x
    a, b = fft(x[0::2]), fft(x[1::2])
    step = SIZE // n
    b = [TURN[i * step] * v for i, v in enumerate(b)]
    return [p + q for p, q in zip(a, b)] + [p - q for p, q in zip(a, b)]


def spectrum(x, at):
    part = x[at:at + SIZE]
    part.extend([0.0] * (SIZE - len(part)))
    return [abs(v) ** 2 for v in fft([v * w for v, w in zip(part, WINDOW)])[:SIZE // 2]]


def measure(left, right):
    both = array.array("f", [max(abs(a), abs(b)) for a, b in zip(left, right)])
    peak = max(both)
    assert peak > 0, "a voice is silent"
    m = {"peak": 20 * math.log10(peak), "before": max(both[:START]), "bad": any(v != v for v in both)}
    first = next(i for i, v in enumerate(both) if v > 0.01 * peak)
    m["onset"] = (first - START) / 48
    blocks = [max(both[i:i + 480]) for i in range(0, len(both), 480)]
    top = blocks.index(max(blocks))
    loud = [i for i, v in enumerate(blocks) if v > 0.01 * peak]
    m["crest"] = top * 10 - 100
    m["decay"] = (loud[-1] - top) * 10
    m["last"] = max(both[-480:]) / peak
    mid = array.array("f", [(a + b) / 2 for a, b in zip(left, right)])
    power = spectrum(mid, max(START, min(top * 480, len(mid) - SIZE)))
    total = sum(power)
    m["centroid"] = sum(i * p for i, p in enumerate(power)) / total * RATE / SIZE
    k = max(range(2, len(power) - 1), key=power.__getitem__)
    a, b, c = (math.log(power[j] + 1e-30) for j in (k - 1, k, k + 1))
    m["strongest"] = (k + 0.5 * (a - c) / (a - 2 * b + c)) * RATE / SIZE
    # A click is a third difference far above those of its neighborhood.
    worst = 0.0
    for x in (left, right):
        d = [abs(p - 3 * q + 3 * r - s) for p, q, r, s in zip(x, x[1:], x[2:], x[3:])]
        tops = [max(d[i:i + 240]) for i in range(0, len(d) - 239, 240)]
        for i in range(START // 240 + 3, len(tops) - 2):
            near = max(tops[i - 2], tops[i - 1], tops[i + 1], tops[i + 2], 1e-4 * peak)
            worst = max(worst, tops[i] / near) if tops[i] > 0.01 * peak else worst
    m["click"] = worst
    m["end"] = both[-1] / peak
    return m


# Peak in dB within 1.5, decay to -40 dB in ms (lowest, highest) and the pitch in
# Hz, 0 where there is none or, for the harpsichord, where any partial can be the
# strongest (tests/audiovoice.vel measures its pitch). Pitches come from the notes that were played. Decays
# of strings are at most two thirds of upstream's T60 (0.14 + 4.1 (1 - damping)^2
# seconds). Other levels and decays are ranges around this port's own output, so
# they catch changes and not errors that were there from the start.
WANT = {
    "analog-brass": (-10.5, 600, 1000, 110), "analog-drone": (-14.0, 700, 1000, 55),
    "analog-lead": (-9.9, 480, 780, 110), "analog-plain": (-10.7, 550, 860, 110),
    "analog-strings": (-10.1, 520, 880, 110), "boom": (-0.8, 900, 1600, 0),
    "braam": (3.2, 480, 800, 49), "chip-metallic": (-3.2, 400, 520, 0),
    "chip-noise": (-0.3, 400, 520, 0), "chip-pulse": (-1.9, 400, 520, 440),
    "chip-triangle": (-9.5, 400, 520, 440), "drum-clap": (-7.5, 20, 80, 0),
    "drum-closed-hat": (-11.8, 0, 30, 0), "drum-flip": (-2.2, 20, 70, 220),
    "drum-kick": (-4.0, 40, 90, 0), "drum-lock": (-4.0, 30, 80, 164.8),
    "drum-open-hat": (-7.3, 60, 160, 0), "drum-ratchet": (-18.9, 40, 110, 0),
    "drum-rim": (8.7, 10, 50, 440), "drum-roll": (-4.0, 300, 520, 1000),
    "drum-shutter": (-10.6, 40, 110, 784), "drum-slide": (-2.6, 100, 190, 1000),
    "drum-switch": (-13.4, 40, 90, 880), "drum-swoosh": (-2.9, 300, 520, 1000),
    "drum-thock": (-5.7, 20, 70, 329.6), "drum-tick": (-18.3, 60, 130, 0),
    "drum-wave": (-3.1, 270, 480, 1000), "ensemble-bow": (-16.7, 450, 700, 220),
    "ensemble-brass": (-10.6, 400, 700, 110), "ensemble-bronze": (-6.1, 450, 700, 440),
    "ensemble-drum": (-7.6, 1000, 1700, 55), "ensemble-sing": (-21.2, 380, 620, 220),
    "fm-0": (-3.1, 700, 1200, 440), "fm-1": (1.4, 700, 1200, 440),
    "fm-2": (1.5, 700, 1200, 440), "fm-3": (-4.2, 700, 1250, 440),
    "modal-bell": (1.2, 700, 1200, 440), "modal-glass": (0.0, 110, 200, 440),
    "modal-membrane": (-1.1, 30, 80, 440), "modal-metal": (-0.3, 60, 130, 440),
    "modal-wood": (-1.9, 20, 60, 440), "reese": (-3.3, 900, 1400, 73.42),
    "riser": (-1.6, 0, 30, 0), "sfx-cascade-tick": (-17.7, 40, 90, 587.3),
    "sfx-cha-ching": (-19.4, 270, 480, 1568), "sfx-highlighter": (-14.7, 40, 110, 0),
    "sfx-key-press": (-17.4, 0, 30, 660), "sfx-key-tick": (-17.3, 0, 30, 660),
    "sfx-lock-hit": (-10.8, 10, 50, 220), "sfx-modal-pop": (-20.1, 20, 70, 740),
    "sfx-page-flip": (-13.5, 20, 70, 0), "sfx-proof-stamp": (-5.3, 100, 190, 55),
    "sfx-stamp-thunk": (-9.6, 30, 80, 55), "sfx-tab-switch": (-17.1, 0, 30, 980),
    "sfx-ticker-tick": (-19.0, 0, 30, 460), "sfx-verify-chime": (-6.1, 450, 780, 587.3),
    "sfx-wipe-zip": (-13.6, 30, 80, 0), "string-harpsichord": (1.8, 1270, 2115, 0),
    "string-nylon": (-6.4, 860, 1433, 220), "string-upright": (-7.2, 607, 1013, 220),
    "string-wire": (-6.1, 906, 1510, 220), "sub": (-7.6, 650, 1050, 73.42),
    "swell": (-6.6, 40, 120, 0), "vocal-a": (-14.5, 700, 1250, 220),
    "vocal-e": (-16.4, 800, 1400, 220), "vocal-i": (-20.8, 850, 1450, 220),
    "vocal-o": (-15.1, 600, 1100, 220), "vocal-u": (-19.0, 800, 1400, 220),
}
# Voices that rise slowly reach 1% of their peak later than a hit.
SLOW = {"riser": 400, "swell": 200, "ensemble-bow": 80, "ensemble-brass": 80, "ensemble-bronze": 80,
        "ensemble-sing": 80, "analog-drone": 12, "braam": 12}
# Whole multiples that the strongest partial may be, 1 where it is left out.
PARTIALS = {"string-wire": 6, "string-nylon": 6, "vocal-u": 5, "ensemble-sing": 5,
            "sfx-verify-chime": 2, "analog-brass": 2, "analog-strings": 2}
# Partials of metal and of a struck drum lie beside the nominal pitch.
LOOSE = {"ensemble-bronze": 0.03, "drum-lock": 0.04, "sfx-stamp-thunk": 0.03, "drum-rim": 0.02}

files = {os.path.basename(p)[:-4]: p for p in sorted(glob.glob(stage + "/*.wav"))}
assert set(files) == set(WANT), set(files) ^ set(WANT)
wrong = []
print("%-20s %7s %8s %7s %6s %6s %8s %9s %6s %7s" % (
    "voice", "peak dB", "before", "onset", "crest", "decay", "centroid", "strongest", "click", "last"))
for name, path in files.items():
    left, right = load(path)
    m = measure(left, right)
    print("%-20s %7.2f %8.1e %7.2f %6d %6d %8.0f %9.1f %6.2f %7.4f" % (
        name, m["peak"], m["before"], m["onset"], m["crest"], m["decay"], m["centroid"], m["strongest"],
        m["click"], m["last"]))
    peak, low, high, pitch = WANT[name]
    part = max(1, min(PARTIALS.get(name, 1), round(m["strongest"] / pitch))) if pitch else 1
    # The reversed attack of a swell has a step 200 ms before its end, where
    # upstream stops the sound that feeds the reverb (swell.blood, exc_len).
    click = 12 if name == "swell" else 2
    for ok, what in (
        (not m["bad"], "holds values that are not numbers"),
        (m["before"] == 0, "sounds before its onset"),
        (m["onset"] < SLOW.get(name, 4), "starts %.2f ms late" % m["onset"]),
        (abs(m["peak"] - peak) < 1.5, "peaks at %.2f dB" % m["peak"]),
        (low <= m["decay"] <= high, "decays in %d ms" % m["decay"]),
        (not pitch or abs(m["strongest"] / (pitch * part) - 1) < LOOSE.get(name, 0.012),
         "is strongest at %.1f Hz" % m["strongest"]),
        (m["click"] < click, "has a click of %.2f" % m["click"]),
        (m["end"] < 0.1, "is cut off at the end of the file"),
    ):
        if not ok:
            wrong.append(name + " " + what)

# The detector itself: a step of 5% of the peak in a quiet place is a click.
left, right = load(files["reese"])
step = 0.05 * max(map(abs, left))
for i in range(START + 24000, len(left)):
    left[i] += step
assert measure(left, right)["click"] > 2, "a step goes unnoticed"
assert not wrong, "\n".join(wrong)
