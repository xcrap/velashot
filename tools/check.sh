#!/bin/sh
# Tests exactly the files that are staged in git, in a clean copy under .build/check.
#
#   sh tools/check.sh base             Draw 14 frames of the films as `main` draws them. Once, first
#   sh tools/check.sh NAME [TEST...]   Tests, shaders and the same frames of what is staged. All
#                                      tests, or only those named. A new NAME for each run
#
# It deletes nothing. A run needs about 10 GB and 5 to 15 minutes, `base` one minute.
set -u
R=$(cd "$(dirname "$0")/.." && pwd); H=$R/.build/check
export VELA=${VELA:-$R/../vela/vela} VELASHOT_TEST_JOBS=${VELASHOT_TEST_JOBS:-6}
[ $# -ge 1 ] || { sed -n 2,9p "$0"; exit 2; }
N=$1; shift
free=$(df -k "$R" | tail -1 | awk '{print int($4/1048576)}')
[ "$free" -ge 25 ] || { echo "not started: only $free GB free"; exit 1; }

# frames DIR LOGS : build the films in a copy and draw 14 frames into DIR/wip.
frames() {
    cd "$1" || exit 1
    for f in celadon copper_relay write_it_plain fur_detail release_day; do
        (./velashot build $f > "$2/b_$f.txt" 2>&1 || { echo "$f FAILS"; tail -4 "$2/b_$f.txt"; }) &
    done
    wait; mkdir -p wip
    ./.build/write_it_plain --stills wip --at f165,f270,f420,f630,f955,f1355,f1650,f2045,f2200 --size 960x540 --samples 2 --jobs 5 > "$2/w.txt" 2>&1
    ./.build/copper_relay --still wip/relay.png --at f92 > "$2/r.txt" 2>&1
    ./.build/celadon --still wip/cup.png --at f57 --size 640x360 --spp 16 --jobs 4 > "$2/c.txt" 2>&1
    ./.build/release_day --still wip/rd41.png --at f41 --size 960x540 --samples 2 --jobs 4 > "$2/d.txt" 2>&1
    ./.build/celadon --still wip/gpu_big.png --at f57 --gpu > "$2/g.txt" 2>&1
    ./.build/fur_detail --still wip/gpu_fur.png --at f20 --size 640x480 --gpu > "$2/f.txt" 2>&1
}

L=$H/logs_$N; mkdir -p "$H" && mkdir "$L" || { echo "take a new name"; exit 1; }
export L; cd "$R" || exit 1
if [ "$N" = base ]; then
    mkdir -p "$H/base" && git archive main | tar -x -C "$H/base" || exit 1
    frames "$H/base" "$L"
    echo "$(ls "$H/base/wip" | wc -l | tr -d ' ') of 14 frames of main drawn"
    exit 0
fi
T=$(git write-tree) || exit 1
C=$H/clean; mkdir -p "$C"; git checkout-index -a -f --prefix="$C/"
if [ $# -gt 0 ]; then printf '%s\n' "$@"; else git ls-files 'tests/*.vel' | sed 's/.*\///; s/\.vel$//'; fi > "$L/all.txt"
cd "$C" || exit 1
python3 native/mac/shaders/translate.py --check && echo "shaders match the packages" || echo "SHADERS ARE OLDER THAN THE PACKAGES"
python3 native/mac/shaders/farcalls.py | tail -1
xargs -P 3 -n 6 sh -c 'nice -n 5 ./velashot test "$@" > "$L/$1.log" 2>&1' sh < "$L/all.txt"
echo "ok: $(cat "$L"/*.log | grep -c '^ok') of $(wc -l < "$L/all.txt" | tr -d ' ')"
cat "$L"/*.log | grep -vE '^ok|built for newer' | cut -c1-200 | head -24
frames "$C" "$L"
n=0
for f in "$H"/base/wip/*.png; do
    if cmp -s "$f" "$C/wip/$(basename "$f")"; then n=$((n + 1)); else echo "$(basename "$f") differs"; fi
done
echo "$n of 14 frames as on main"
cd "$R" && [ "$(git write-tree)" = "$T" ] && echo "the staged files are still the tested ones: $T" || echo "THE STAGED FILES CHANGED DURING THE TEST"
