#!/bin/sh
# 0 verified, 2 wrong host, 3 host toolchain/build, 4 no Metal device,
# 5 shader or pipeline, 6 dispatch failure, 7 incorrect readback.
set -eu
if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
    echo "This check needs an arm64 macOS runner." >&2
    exit 2
fi
cd "$(dirname "$0")" || exit 3
build=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/metal-probe.XXXXXX") || exit 3
if ! xcrun --sdk macosx clang -fobjc-arc -framework Foundation -framework Metal \
    probe.m -o "$build/probe" || [ ! -x "$build/probe" ]; then
    echo "Could not build the host probe with the macOS SDK." >&2
    exit 3
fi
exec "$build/probe"
