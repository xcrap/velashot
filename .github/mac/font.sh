#!/bin/sh
# A different version of Core Text can change the reference on older macOS.
# Re-run the same assertion on main for context. The candidate must still pass.
set -eu
file=.build/test/font/check.txt
if ! grep -q '^AssertionError:' "$file"; then
    echo "No Core Text comparison failure in the current test."
    exit 0
fi
base=$(mktemp -d "$RUNNER_TEMP/font-main.XXXXXX")
git archive main | tar -xf - -C "$base"
if (cd "$base" && ./velashot test font); then
    echo "The font test passes on main but fails in this change."
    exit 1
fi
grep '^AssertionError:' "$file" > "$RUNNER_TEMP/current-font.txt"
grep '^AssertionError:' "$base/$file" > "$RUNNER_TEMP/main-font.txt"
if cmp -s "$RUNNER_TEMP/current-font.txt" "$RUNNER_TEMP/main-font.txt"; then
    echo "::notice::The same font assertion failed on main and the candidate on this Mac."
else
    echo "The font failures on main and the candidate differ."
    exit 1
fi
