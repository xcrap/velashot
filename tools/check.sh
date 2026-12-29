#!/bin/sh
# Tests exactly the files that are staged in git, in a clean copy under .build/check.
#
#   sh tools/check.sh base             Draw 14 frames from tools/frame-reference. Once, first
#   sh tools/check.sh NAME [TEST...]   Tests, shaders and the same frames of what is staged. All
#                                      tests, or only those named. A new NAME for each run
# Full runs also compare 2D stills and sequences at 1080p and qualify the build for timing.
#
# It deletes nothing. A run needs about 10 GB and 5 to 15 minutes, `base` one minute.
# The suite needs ffmpeg and ffprobe. A complete run records the tested Git tree.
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
# The renderer now lives on main. Keep comparing with the original CPU
# renderer even when testing a clean checkout of the latest main.
reference=$(git show :tools/frame-reference)
if ! printf '%s\n' "$reference" | grep -Eq '^[0-9a-f]{40}$' ||
   [ "$(git rev-parse --verify "$reference^{commit}")" != "$reference" ]; then
    echo "Missing frame reference. Use a full clone of Velashot." >&2
    exit 1
fi
if [ "$N" = base ]; then
    if [ -e "$H/base" ] || [ -e "$L" ]; then
        old=$(mktemp -d "$H/previous_base.XXXXXX")
        [ ! -e "$H/base" ] || mv "$H/base" "$old/"
        [ ! -e "$L" ] || mv "$L" "$old/"
    fi
    mkdir "$L"
    checkout "$reference" "$H/base"
    frames "$H/base"
    (cd "$H/base" && shasum wip/*.png) > "$L/frames.sha"
    printf '%s\n' "$reference" > "$L/main.txt"
    echo "14 of 14 reference frames drawn"
    exit 0
fi

if [ ! -s "$H/logs_base/main.txt" ] || [ "$(cat "$H/logs_base/main.txt")" != "$reference" ] ||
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
# Keep the original stages intact during a retry. All new tests run in fresh stages.
resume=0
if [ "${VELASHOT_RESUME:-0}" = 1 ] && [ "$#" = 0 ]; then resume=1; fi
if [ "$resume" = 0 ] && [ -d "$L/previous/.build/test" ]; then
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
todo=$L/all.txt
if [ "$resume" = 1 ]; then
    python3 -B tools/retry-tests.py "$L" "$T"
    todo=$L/todo.txt
fi
echo "Running $(awk 'END {print NR}' "$todo") tests in batches of six."
status=0
xargs -P 3 -n 6 sh -c '
    echo "Testing $*"
    nice -n 5 ./velashot test "$@" > "$L/$1.log" 2>&1
' sh < "$todo" || status=$?
python3 - "$L" "$status" <<'PY'
from pathlib import Path
import re, sys

logs = Path(sys.argv[1])
manifest = logs / "all.txt"
tests = manifest.read_text().splitlines()
reuse = logs / "reused.txt"
reused = set(reuse.read_text().splitlines()) if reuse.exists() else set()
passed = list(reused)
failures = []
for log in sorted(logs.glob("*.log")):
    text = log.read_text(errors="replace")
    passed.extend(re.findall(r"^ok[ \t]+([a-zA-Z0-9_]+)[ \t]*$", text, re.M))
    if re.search(r"^FAIL\b", text, re.M):
        failures.append(log)
        print(f"Failure in {log}\n{text[-2000:]}", file=sys.stderr)
if failures or sys.argv[2] != "0" or sorted(passed) != sorted(tests):
    missing = sorted(set(tests) - set(passed))
    print(f"Test count: {len(passed)} of {len(tests)}")
    if missing:
        print("Failed tests: " + ", ".join(missing))
    raise SystemExit(f"Test failure in {logs}")
print(f"ok: {len(passed)} of {len(tests)}")
for name in tests:
    root = logs / "previous" if name in reused else Path.cwd()
    stage = Path(".build/test") / name
    outputs = [stage / "out.txt", stage / "err.txt"]
    if Path("tests", name + ".py").is_file():
        outputs.append(stage / "check.txt")
    for path in outputs:
        # retry-tests.py has checked reused timestamps against their original batch.
        source = root / path
        if not source.is_file() or (name not in reused and source.stat().st_mtime_ns < manifest.stat().st_mtime_ns):
            raise SystemExit(f"Missing or stale test output: {path}")
        text = source.read_text(errors="replace")
        if name.startswith("gpu") or name in ("encode", "mediacopy"):
            if re.search(r"\b(skipped|not checked)\b", text, re.I):
                raise SystemExit(f"GPU or movie check skipped: {path}")
        elif re.search(r"^(skipped|not checked)\b", text, re.I | re.M):
            print(f"Check reported a skip in {path}")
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
    if image.name not in sizes:
        if original.read_bytes() != image.read_bytes():
            raise SystemExit(f"CPU frame changed: {image}")
        same += 1
        continue
    a, b = pixels(original), pixels(image)
    if len(a) != len(b) or len(a) != sizes[image.name]:
        raise SystemExit(f"Wrong GPU frame size: {image}")
    peak = total = changed = 0
    for x, y in zip(a, b):
        if x != y:
            changed += 1
            total += abs(x-y)
            peak = max(peak, abs(x-y))
    print(f"{image.name}  max {peak}  mean {total/len(a):.8f}  {changed}/{len(a)} channels changed")
    if peak > 1 or total * 50 >= len(a):
        raise SystemExit(f"GPU frame outside tolerance: {image}")
if same != 12:
    raise SystemExit(f"Expected 12 CPU frames, got {same}")
print("All 12 CPU frames match the reference byte for byte. Both GPU frames passed.")
PY
if [ "$#" -eq 0 ]; then
    # Compare the same 2D frames as hosted CI, using the exact staged binaries.
    python3 -B - "$L" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, ".github/mac")
from frames import STILLS, compare_gpu, compare_sequences
for film, frame in STILLS:
    compare_gpu(Path.cwd(), Path(sys.argv[1]), film, frame)
print("All four 1080p GPU comparisons passed.")
compare_sequences(Path.cwd(), Path(sys.argv[1]))
PY
fi
cd "$R"
[ "$(git write-tree)" = "$T" ] || { echo "THE STAGED FILES CHANGED DURING THE TEST" >&2; exit 1; }
[ "$(git show :tools/frame-reference)" = "$reference" ] || { echo "reference changed during the test" >&2; exit 1; }
# A resumed check can time the local build, but cannot certify a fresh full run.
if [ "$#" -eq 0 ]; then
    marker=checked-tree
    if [ -s "$L/reused.txt" ]; then marker=resumed-tree; fi
    printf '%s\n' "$T" > "$C/.build/$marker"
fi
echo "the staged files are still the tested ones: $T"
