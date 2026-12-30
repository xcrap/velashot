#!/bin/sh
set -eu
test "$(uname -sm)" = "Darwin arm64"
dir=$RUNNER_TEMP/vela
sh tools/checkout-vela.sh "$dir"
echo "VELA=$dir/vela" >> "$GITHUB_ENV"
