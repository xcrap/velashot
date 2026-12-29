#!/bin/bash
# Run in a new clone of the Mac candidate, beside its own pinned Vela checkout.
# Invocations keep their reports and benchmark movies under separate Desktop folders.
set -euo pipefail

stop() { echo "$*" >&2; exit 1; }
case "${1:-}" in
    ""|--preflight|--check-only) ;;
    *) stop "Usage: bash tools/check-mac.sh [--preflight|--check-only]" ;;
esac
[ "$#" -le 1 ] || stop "Give at most one option."
[ "$(uname -sm)" = "Darwin arm64" ] || stop "Run in a native Apple Silicon Mac terminal."
[ "${VELASHOT_NO_GPU:-0}" = 0 ] || stop "Unset VELASHOT_NO_GPU first."
[ -z "${GIT_DIR:-}${GIT_WORK_TREE:-}${GIT_INDEX_FILE:-}" ] || stop "Unset Git checkout overrides first."
cd "$(dirname "$0")/.."
root=$PWD
export PATH="$PATH:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin"
# Render defaults only. For example, temporal merge can force one worker.
for setting in ${!BLOODSHOT_@}; do unset "$setting"; done
export PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0
# check.sh already runs three batches at a time.
export VELASHOT_TEST_JOBS=${VELASHOT_TEST_JOBS:-2}
for tool in git python3 rustc xcrun clang ffmpeg ffprobe; do
    command -v "$tool" >/dev/null || stop "Missing $tool. Nothing installed."
done
git diff --quiet -- || stop "Tracked files have unstaged changes. Use a fresh clone."
git diff --cached --check
tree=$(git write-tree)
main=$(git rev-parse --verify 'main^{commit}') || stop "Clone on main before running the checks."
[ "$main" = "$(git rev-parse --verify 'origin/main^{commit}')" ] || stop "Local main differs from origin/main."
reference=$(git show :tools/frame-reference)
[[ $reference =~ ^[0-9a-f]{40}$ ]] && git cat-file -e "$reference^{commit}" ||
    stop "Missing frame reference. Use a full clone of Velashot."
[ "$(df -Pk . | awk 'END {print int($4/1048576)}')" -ge 25 ] || stop "Need at least 25 GiB free."
[ -d "$HOME/Desktop" ] || stop "The current account needs a Desktop."
if [ -n "${VELASHOT_REPORT_DIR:-}" ]; then
    # mac-check captures even the earliest preflight messages in this run's log.
    report=$VELASHOT_REPORT_DIR
    [ -d "$report" ] && [ "$(dirname "$report")" = "$HOME/Desktop" ] || stop "Invalid report folder."
else
    report=$(mktemp -d "$HOME/Desktop/Velashot-check-XXXXXX")
    exec > >(tee "$report/report.txt") 2>&1
fi
echo "Results in $report"
echo "Main $main"
echo "Frame reference $reference"
echo "Candidate $(git rev-parse HEAD), staged tree $tree"
rustc --version
python3 --version
ffprobe -version | sed -n '1p'
encoders=$(ffmpeg -hide_banner -encoders)
for codec in libx264 libx264rgb libx265 libsvtav1 libvpx-vp9 libopus; do
    grep -qw "$codec" <<<"$encoders" || stop "The selected FFmpeg lacks $codec."
done
ffmpeg -hide_banner -h encoder=libx265 2>&1 | grep -w yuv420p10le >/dev/null ||
    stop "The selected FFmpeg lacks 10-bit HEVC support."

mkdir -p .build
work=$(mktemp -d "$root/.build/mac-XXXXXX")
export RUNNER_TEMP="$work"
printf 'kernel void ping() {}\n' > "$work/ping.metal"
xcrun metal -c "$work/ping.metal" -o "$work/ping.air"
sh .github/mac/check.sh | tee "$work/probe.txt"
grep -q 'supportsRaytracing=1,' "$work/probe.txt" || stop "Metal ray tracing is required for the full check."
grep -qx 'Desktop session: 1' "$work/probe.txt" || stop "Run in a logged-in desktop session to test movie encoding."

pin=b79c94c54eda233a4d210d2919b6ad81de41c09b
dir="$(dirname "$root")/vela"
if [ ! -e "$dir" ] && [ ! -L "$dir" ]; then
    git clone --branch dev/0.8 https://github.com/xcrap/vela.git "$dir"
    git -C "$dir" checkout --detach "$pin"
    git -C "$dir" submodule update --init --recursive
fi
[ -x "$dir/vela" ] && [ "$(git -C "$dir" rev-parse HEAD)" = "$pin" ] ||
    stop "Use a fresh parent folder. The existing sibling is not pinned Vela."
changes=$(git -C "$dir" status --porcelain --ignore-submodules=none)
[ -z "$changes" ] ||
    stop "Existing Vela checkout has changes. Use a fresh parent folder."
git -C "$dir" submodule status --recursive | awk '/^ / {ok++} END {exit (NR != 14 || ok != NR)}' ||
    stop "Expected all 14 pinned Vela submodules. Use a fresh parent folder."
export VELA="$dir/vela"
echo "Vela $pin, all 14 submodules ready."
python3 -B native/mac/shaders/translate.py --check
[ "${1:-}" != --preflight ] || exit 0

name="mac_$(date +%Y%m%d_%H%M%S)_$$"
echo "Detailed logs in $root/.build/check/logs_base and $root/.build/check/logs_$name"
check="$root/.build/check"
if [ "${VELASHOT_RESUME:-0}" = 1 ] && [ -f "$check/logs_base/main.txt" ] &&
    [ "$(cat "$check/logs_base/main.txt")" = "$reference" ] &&
    [ "$(awk 'END {print NR}' "$check/logs_base/frames.sha")" = 14 ] &&
    (cd "$check/base" && shasum -c "$check/logs_base/frames.sha" >/dev/null); then
    echo "Verified all 14 reference frames from the previous run."
else
    echo "Drawing 14 reference frames from $reference."
    sh tools/check.sh base
fi
sh tools/check.sh "$name"
clean="$check/clean"
marker=checked-tree
if [ "${VELASHOT_RESUME:-0}" = 1 ] && [ -f "$clean/.build/resumed-tree" ]; then marker=resumed-tree; fi
[ "$(cat "$clean/.build/$marker")" = "$tree" ] && [ "$(git write-tree)" = "$tree" ] &&
    [ "$(git rev-parse 'main^{commit}')" = "$main" ] || stop "The candidate or baseline changed."

cp "$root/.build/check/logs_$name/"*.ppm "$report/"
cp -R "$root/.build/check/logs_$name/sequences" "$report/"
if [ "${1:-}" != --check-only ]; then
    python3 -B tools/bench2d.py --out "$report"
fi
echo "Done. Results in $report"
