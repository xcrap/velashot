#!/bin/sh
# Fetch the exact compiler revision for both a fresh Mac runner and local setup.
set -eu
dir=${1:?Usage: sh tools/checkout-vela.sh DESTINATION}
pin=b79c94c54eda233a4d210d2919b6ad81de41c09b

if [ ! -e "$dir" ] && [ ! -L "$dir" ]; then
    mkdir "$dir"
    git -C "$dir" init --quiet
    git -C "$dir" remote add origin https://github.com/xcrap/vela.git
    git -C "$dir" fetch --quiet --no-tags --depth=1 origin "$pin"
    git -C "$dir" checkout --quiet --detach "$pin"
    git -C "$dir" submodule update --quiet --init --recursive --jobs 4
fi

# Never switch or update an existing checkout.
if [ ! -x "$dir/vela" ] || [ "$(git -C "$dir" rev-parse HEAD)" != "$pin" ]; then
    echo "Expected Vela $pin at $dir. Use a fresh directory." >&2
    exit 1
fi
changes=$(git -C "$dir" status --porcelain --ignore-submodules=none)
if [ -n "$changes" ]; then
    echo "Vela checkout has changes. Use a fresh directory." >&2
    exit 1
fi
modules=$(git -C "$dir" submodule status --recursive)
if ! printf '%s\n' "$modules" | awk '/^ / {ok++} END {exit (NR != 14 || ok != NR)}'; then
    echo "Expected all 14 pinned Vela submodules. Use a fresh directory." >&2
    exit 1
fi
echo "Vela $pin, all 14 submodules ready."
