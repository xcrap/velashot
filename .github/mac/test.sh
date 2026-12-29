#!/bin/sh
# A test process can return success when all of its Metal checks were skipped.
set -eu
set -- clock published host canvas draw font layer effect transition stampglitch stampstorm \
    gpu gpucanvas gpuink gpupaint gpulook gpueffect gpustamp gpusprite gpucloth gpulens gpucodec gpu2d
status=0
./velashot test "$@" || status=$?
for name do
    case "$name" in gpu*) ;; *) continue ;; esac
    dir=".build/test/$name"
    for file in "$dir/out.txt" "$dir/err.txt" "$dir/check.txt"; do
        if [ ! -f "$file" ]; then
            echo "Missing $file"
            status=1
        elif grep -Ei 'skipped|not checked' "$file"; then
            echo "GPU coverage missing for $name in $file"
            status=1
        fi
    done
done
exit "$status"
