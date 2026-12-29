#!/bin/sh
set -eu
test "$(uname -sm)" = "Darwin arm64"
test "$GITHUB_ACTIONS" = true
# xcrun can find the Metal stub even when Xcode lacks the compiler.
printf 'kernel void ping() {}\n' > "$RUNNER_TEMP/ping.metal"
compile() {
    xcrun metal -c "$RUNNER_TEMP/ping.metal" -o "$RUNNER_TEMP/ping.air"
}
if ! compile; then
    xcodebuild -downloadComponent MetalToolchain
    compile
fi
python3 -B native/mac/shaders/farcalls.py
