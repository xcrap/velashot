#!/bin/sh
# The camera helper alone needs a camera access declaration. Keep the existing
# performance CLI and all other renderers free of that permission.
set -eu
if [ "$(sw_vers -productVersion | cut -d. -f1)" -lt 14 ]; then
    echo "performance live requires macOS 14 or newer" >&2
    exit 1
fi
dir=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
build="$dir/../../.build/tools"
mkdir -p "$build"
signature=$(cat "$dir/live.swift" "$dir/live.plist" | shasum -a 256 | cut -d' ' -f1)
binary="$build/body-$signature"
if [ ! -x "$binary" ]; then
    work=$(mktemp -d "$build/body.XXXXXX")
    trap 'rm -rf "$work"' EXIT
    xcrun swiftc -swift-version 5 -target arm64-apple-macosx14.0 -parse-as-library \
        -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist -Xlinker "$dir/live.plist" \
        "$dir/live.swift" -o "$work/body"
    mv -f "$work/body" "$binary"
    rmdir "$work"
    trap - EXIT
fi
exec "$binary" "$@"
