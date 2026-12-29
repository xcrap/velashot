#!/bin/sh
# Use a fresh, public checkout. Do not rely on the latest dev/0.8.
set -eu
test "$(uname -sm)" = "Darwin arm64"
pin=b79c94c54eda233a4d210d2919b6ad81de41c09b
dir=$RUNNER_TEMP/vela
git clone --quiet --branch dev/0.8 https://github.com/xcrap/vela.git "$dir"
git -C "$dir" checkout --detach "$pin"
test "$(git -C "$dir" rev-parse HEAD)" = "$pin"
git -C "$dir" submodule update --quiet --init --recursive --jobs 4
git -C "$dir" submodule status --recursive > "$RUNNER_TEMP/submodules"
awk '/^ / {ok++} END {exit (NR != 14 || ok != NR)}' "$RUNNER_TEMP/submodules"
echo "Vela $pin with all 14 submodules"
echo "VELA=$dir/vela" >> "$GITHUB_ENV"
