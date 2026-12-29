"""Work out the random orders again, and compare the advance tables with upstream's
source when a copy is here."""
import pathlib
import re
import sys

stage = pathlib.Path(sys.argv[1])
WORD = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15


def finish(x):
    y = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & WORD
    z = (y ^ (y >> 27)) * 0x94D049BB133111EB & WORD
    return z ^ (z >> 31)


def splitmix_hash(seed):  # display_line.blood
    return finish((seed + 1) * GOLDEN & WORD)


def mix64(x):  # std/hash_fast.blood
    a = (x ^ (x >> 33)) * 18397679294719823053 & WORD
    b = (a ^ (a >> 33)) * 14181476777654086739 & WORD
    return b ^ (b >> 33)


def shuffled(index, count, seed):  # text_animator_range.blood
    rank = index
    for i in range(16):
        key = finish((seed + (i + 1) * GOLDEN) & WORD)
        pivot = key % count
        other = pivot - rank if pivot >= rank else count - (rank - pivot)
        if mix64(key ^ min(rank, other)) & 1:
            rank = other
    return rank


orders = 0
for line in (stage / "out.txt").read_text().splitlines():
    kind, *rest = line.split() or [""]
    if kind not in ("random", "shuffle"):
        continue
    seed, *got = map(int, rest)
    seed *= 977
    if kind == "random":
        base = (seed << 32) ^ 0x517CC1B727220A95
        keys = [splitmix_hash(base ^ i) for i in range(11)]
        want = [sorted(keys).index(k) for k in keys]
    else:
        want = [shuffled(i, 11, seed) for i in range(11)]
    assert got == want, (kind, seed, got, want)
    assert sorted(got) == list(range(11))
    orders += 1
assert orders == 24

source = pathlib.Path(__file__).parent.parent / ".upstream/bloodshot/src/stage/text/metrics.blood"
if not source.exists():
    print("no upstream copy to compare with")
    sys.exit()
words = source.read_text()
names = {0: "REGULAR", 1: "MEDIUM", 2: "SEMIBOLD", 3: "BOLD", 5: "LIGHT"}
seen = 0
for line in (stage / "out.txt").read_text().splitlines():
    if line.startswith("sf "):
        face, *got = line[3:].split()
        want = []
        for design in ("TEXT", "DISPLAY"):
            body = re.search(r"SF_%s_%s: \[u16; 99\] = \[(.*?)\]" % (names[int(face)], design), words, re.S)
            want += [float(v) for v in re.findall(r"\d+", body.group(1))]
        assert [float(v) for v in got] == want, names[int(face)]
        seen += 1
assert seen == 5
