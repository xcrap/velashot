#!/bin/sh
# Tests exactly the files that are staged in git, in a clean copy under .build/check.
#
#   sh tools/check.sh base             Draw 14 frames of the films as `main` draws them. Once, first
#   sh tools/check.sh NAME [TEST...]   Tests, shaders and the same frames of what is staged. All
#                                      tests, or only those named. A new NAME for each run
#
# It deletes nothing. A run needs about 10 GB and 5 to 15 minutes, `base` one minute.
# Different GPU pictures need ffmpeg for the pixel comparison.
set -eu
R=$(cd "$(dirname "$0")/.." && pwd)
H=$R/.build/check
export VELA=${VELA:-$R/../vela/vela} VELASHOT_TEST_JOBS=${VELASHOT_TEST_JOBS:-6}
export PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0
[ $# -ge 1 ] || { sed -n 2,9p "$0"; exit 2; }
N=$1; shift
case "$N" in ''|*/*) echo "give the run a name without slashes" >&2; exit 2 ;; esac
free=$(df -k "$R" | tail -1 | awk '{print int($4/1048576)}')
[ "$free" -ge 25 ] || { echo "not started: only $free GB free"; exit 1; }

# Build a fresh copy from a fixed tree, even if the index changes while we work.
checkout() {
    mkdir "$2"
    GIT_INDEX_FILE="$L/index" git read-tree "$1"
    GIT_INDEX_FILE="$L/index" git checkout-index -a --prefix="$2/"
}

draw() {
    log=$L/$1.txt; shift
    "$@" > "$log" 2>&1 || { echo "render failed, see $log" >&2; tail -10 "$log" >&2; exit 1; }
}

# Build the films and draw 14 frames. Wait for every build even if one fails.
frames() (
    cd "$1"
    pids=
    films="celadon copper_relay write_it_plain fur_detail release_day"
    for f in $films; do
        ./velashot build "$f" > "$L/b_$f.txt" 2>&1 &
        pids="$pids $!"
    done
    failed=0
    for pid in $pids; do wait "$pid" || failed=1; done
    if [ "$failed" != 0 ]; then
        echo "build failed, see $L/b_*.txt" >&2
        tail -n 4 "$L"/b_*.txt >&2
        exit 1
    fi
    for f in $films; do
        [ -x ".build/$f" ] && [ "$(tail -1 "$L/b_$f.txt")" = "$PWD/.build/$f" ] ||
            { echo "missing build result, see $L/b_$f.txt" >&2; exit 1; }
    done
    mkdir wip
    draw w ./.build/write_it_plain --stills wip --at f165,f270,f420,f630,f955,f1355,f1650,f2045,f2200 --size 960x540 --samples 2 --jobs 5
    draw r ./.build/copper_relay --still wip/relay.png --at f92
    draw c ./.build/celadon --still wip/cup.png --at f57 --size 640x360 --spp 16 --jobs 4
    draw d ./.build/release_day --still wip/rd41.png --at f41 --size 960x540 --samples 2 --jobs 4
    draw g ./.build/celadon --still wip/gpu_big.png --at f57 --gpu
    draw f ./.build/fur_detail --still wip/gpu_fur.png --at f20 --size 640x480 --gpu
    python3 - "$L" <<'PY'
from pathlib import Path
import sys

names = {"f%d.png" % n for n in (165, 270, 420, 630, 955, 1355, 1650, 2045, 2200)}
names.update(("relay.png", "cup.png", "rd41.png", "gpu_big.png", "gpu_fur.png"))
actual = {p.name for p in Path("wip").glob("*.png") if p.is_file() and p.stat().st_size}
if actual != names:
    raise SystemExit(f"Missing or unexpected frames in {Path('wip').resolve()}: {actual ^ names}")
for f in ("g.txt", "f.txt"):
    log = Path(sys.argv[1]) / f
    text = log.read_text(errors="replace")
    if "--gpu:" in text or "--gpu changed nothing" in text:
        raise SystemExit(f"GPU warning in {log}")
PY
)

cd "$R"
mkdir -p "$H"
# The shell keeps this open until the last worker has finished with clean.
exec 8>>"$H/.lock"
python3 - <<'PY'
import fcntl

try:
    fcntl.flock(8, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("another check is running")
PY
L=$H/logs_$N
export L
if [ "$N" = base ]; then
    main=$(git rev-parse --verify 'main^{commit}')
    if [ -e "$H/base" ] || [ -e "$L" ]; then
        old=$(mktemp -d "$H/previous_base.XXXXXX")
        [ ! -e "$H/base" ] || mv "$H/base" "$old/"
        [ ! -e "$L" ] || mv "$L" "$old/"
    fi
    mkdir "$L"
    checkout "$main" "$H/base"
    frames "$H/base"
    (cd "$H/base" && shasum wip/*.png) > "$L/frames.sha"
    printf '%s\n' "$main" > "$L/main.txt"
    echo "14 of 14 frames of main drawn"
    exit 0
fi

main=$(git rev-parse --verify 'main^{commit}')
if [ ! -s "$H/logs_base/main.txt" ] || [ "$(cat "$H/logs_base/main.txt")" != "$main" ] ||
   ! (cd "$H/base" && shasum -c "$H/logs_base/frames.sha" >/dev/null); then
    echo "missing or changed reference frames, run sh tools/check.sh base" >&2
    exit 1
fi
mkdir "$L" || { echo "take a new name" >&2; exit 1; }
T=$(git write-tree)
C=$H/clean
# Never overlay sources or frames from another tree. Reuse the large test
# folder only. The launcher rebuilds each selected test in a fresh stage.
[ ! -e "$C" ] || mv "$C" "$L/previous"
checkout "$T" "$C"
if [ -d "$L/previous/.build/test" ]; then
    mkdir "$C/.build"
    mv "$L/previous/.build/test" "$C/.build/"
fi
cd "$C"
python3 native/mac/shaders/translate.py --check
echo "shaders match the packages"
python3 native/mac/shaders/farcalls.py > "$L/farcalls.txt" || { cat "$L/farcalls.txt" >&2; exit 1; }
tail -1 "$L/farcalls.txt"

python3 - "$@" > "$L/all.txt" <<'PY'
from pathlib import Path
import re, sys

available = {p.stem for p in Path("tests").glob("*.vel")}
names = sys.argv[1:] or sorted(available)
if not names or len(set(names)) != len(names):
    raise SystemExit("Empty or duplicate test selection")
for name in names:
    if name not in available or not re.fullmatch(r"[a-zA-Z0-9_]+", name):
        raise SystemExit(f"Unknown test {name}")
    print(name)
PY
status=0
xargs -P 3 -n 6 sh -c 'nice -n 5 ./velashot test "$@" > "$L/$1.log" 2>&1' sh < "$L/all.txt" || status=$?
python3 - "$L" "$status" <<'PY'
from pathlib import Path
import re, sys

logs = Path(sys.argv[1])
manifest = logs / "all.txt"
tests = manifest.read_text().splitlines()
passed = []
for log in logs.glob("*.log"):
    text = log.read_text(errors="replace")
    passed.extend(re.findall(r"^ok[ \t]+([a-zA-Z0-9_]+)[ \t]*$", text, re.M))
    if re.search(r"^FAIL\b", text, re.M):
        print(f"Failure in {log}\n{text[-2000:]}", file=sys.stderr)
        raise SystemExit(1)
print(f"ok: {len(passed)} of {len(tests)}")
if sys.argv[2] != "0" or sorted(passed) != sorted(tests):
    raise SystemExit(f"Test failure in {logs}, missing {sorted(set(tests) - set(passed))}")
for name in tests:
    stage = Path(".build/test") / name
    outputs = [stage / "out.txt", stage / "err.txt"]
    if Path("tests", name + ".py").is_file():
        outputs.append(stage / "check.txt")
    for path in outputs:
        if not path.is_file() or path.stat().st_mtime_ns < manifest.stat().st_mtime_ns:
            raise SystemExit(f"Missing or stale test output: {path}")
        if name.startswith("gpu") and re.search(r"\b(skipped|not checked)\b", path.read_text(errors="replace"), re.I):
            raise SystemExit(f"GPU test skipped: {path}")
PY

frames "$C"
python3 - "$H/base/wip" <<'PY'
from pathlib import Path
import subprocess, sys

sizes = {"gpu_big.png": 1920 * 1080 * 3, "gpu_fur.png": 640 * 480 * 3}
def pixels(path):
    return subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", path,
                                    "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])

same = 0
for image in sorted(Path("wip").glob("*.png")):
    original = Path(sys.argv[1]) / image.name
    if original.read_bytes() == image.read_bytes():
        same += 1
    elif image.name in sizes:
        a, b = pixels(original), pixels(image)
        if len(a) != len(b) or len(a) != sizes[image.name]:
            raise SystemExit(f"Wrong GPU frame size: {image}")
        differences = [abs(x-y) for x, y in zip(a, b) if x != y]
        if max(differences, default=0) > 1 or sum(differences) * 50 >= len(a):
            raise SystemExit(f"GPU frame outside tolerance: {image}")
        print(f"{image.name} differs within tolerance")
    else:
        raise SystemExit(f"CPU frame changed: {image}")
print(f"{same} of 14 frames as on main")
PY
cd "$R"
[ "$(git write-tree)" = "$T" ] || { echo "THE STAGED FILES CHANGED DURING THE TEST" >&2; exit 1; }
[ "$(git rev-parse --verify 'main^{commit}')" = "$main" ] || { echo "main changed during the test" >&2; exit 1; }
echo "the staged files are still the tested ones: $T"
