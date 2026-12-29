#!/bin/sh
# A test process can return success when all of its Metal checks were skipped.
set -eu
[ "$#" -gt 0 ] || exit 2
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
