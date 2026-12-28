"""Read the files with Python's wave module and redo the dither independently."""
import math, struct, sys, wave

MASK = (1 << 64) - 1


def splitmix(state):
    while True:
        state = (state + 0x9E3779B97F4A7C15) & MASK
        z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        yield ((z ^ (z >> 31)) >> 40) / (1 << 24)


def read(name, frames, rate):
    path = "%s/%s.wav" % (sys.argv[1], name)
    with wave.open(path) as f:
        assert f.getparams()[:4] == (2, 2, rate, frames), (name, f.getparams())
        data = struct.unpack("<%dh" % (2 * frames), f.readframes(frames))
    raw = open(path, "rb").read()
    # RIFF size, format size and tag, byte rate, block size and data size.
    assert struct.unpack("<I", raw[4:8])[0] == len(raw) - 8
    assert struct.unpack("<IHHIIHH", raw[16:36]) == (16, 1, 2, rate, rate * 4, 4, 16)
    assert struct.unpack("<I", raw[40:44])[0] == len(raw) - 44
    return data


def quantize(samples):
    # encode_pcm_samples_i16 in Blood pkg/audio/core/buffer.blood.
    draw = splitmix(0xD17E5F3A9C124B8D)
    for x in samples:
        a, b = next(draw), next(draw)
        q = math.floor(max(-0.99996, min(0.99996, x)) * 32767.0 + (a - b) + 0.5)
        yield max(-32767, min(32767, q))


ramp = []
for i in range(40000):
    x = (i - 20000.0) / 19000.0
    ramp += [x, -x * 0.37]
got = read("ramp", 40000, 48000)
assert got == tuple(quantize(ramp))
assert min(got) == -32767 and max(got) == 32767
error = [q - x * 32767 for q, x in zip(got, ramp) if abs(x) < 0.999]
assert max(map(abs, error)) <= 1.5 and abs(sum(error) / len(error)) < 0.02
quiet = read("silence", 48000, 44100)
assert set(quiet) == {-1, 0, 1} and quiet == tuple(quantize([0.0] * 96000))
read("empty", 0, 48000)
print("wav ok")
