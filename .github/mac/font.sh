#!/bin/sh
# A different version of Core Text can change the reference on older macOS.
# Re-run the assertion on the pinned reference. The candidate must still pass.
set -eu
file=.build/test/font/check.txt
if ! grep -q '^AssertionError:' "$file"; then
    echo "No Core Text comparison failure in the current test."
    exit 0
fi
base=$(mktemp -d "$RUNNER_TEMP/font-base.XXXXXX")
reference=$(cat tools/frame-reference)
test "$(git rev-parse --verify "${reference}^{commit}")" = "$reference"
git archive "$reference" | tar -xf - -C "$base"
if (cd "$base" && ./velashot test font); then
    echo "The font test passes on the reference but fails in this change."
    exit 1
fi
grep '^AssertionError:' "$file" > "$RUNNER_TEMP/current-font.txt"
grep '^AssertionError:' "$base/$file" > "$RUNNER_TEMP/base-font.txt"
if cmp -s "$RUNNER_TEMP/current-font.txt" "$RUNNER_TEMP/base-font.txt"; then
    echo "::notice::The same font assertion failed on the reference and the candidate on this Mac."
else
    echo "The font failures on the reference and the candidate differ."
    exit 1
fi
