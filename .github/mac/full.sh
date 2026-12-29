#!/bin/sh
# The previous steps checked GPU coverage and fetched the pinned frame reference.
set -eu
test "$(uname -sm)" = "Darwin arm64"
test "$GITHUB_ACTIONS" = true
free=$(df -Pk . | awk 'END {print int($4/1048576)}')
if [ "$free" -lt 25 ]; then
    echo "Full check blocked. Only $free GiB free, need 25."
    exit 1
fi
if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then
    HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALL_CLEANUP=1 brew install ffmpeg
fi
test "$(git write-tree)" = "$(git rev-parse 'HEAD^{tree}')"
sh tools/check.sh base
VELASHOT_TEST_JOBS=1 sh tools/check.sh mac
