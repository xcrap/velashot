#!/bin/sh
# Compile native/mac into native/mac.a, which host.link names. Vela's driver
# takes no Objective-C, so the launcher runs this first. Clang modules make
# every object ask the linker for the Apple frameworks it uses, and a film that
# calls none of them links none. Does nothing while the archive is up to date.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
header=$1
archive=$here/mac.a
# The shader of packages/worldwide is a translation of packages. This does nothing while it
# is up to date, and marks it when a package cannot be translated. Without python3 the file
# in the repository is used.
translate=$here/mac/shaders/translate.py
if [ -f "$translate" ] && [ -d "$here/../packages/tracewide" ] && command -v python3 >/dev/null 2>&1; then
    python3 "$translate" >&2 || true
fi
# clang reads the oldest macOS to run on from MACOSX_DEPLOYMENT_TARGET.
stamp=$({ echo "${MACOSX_DEPLOYMENT_TARGET-}"; cat "$0" "$header" "$here"/mac/*.[mh] "$here"/mac/shaders/*; } | /usr/bin/shasum | cut -c 1-40)
[ ! -f "$archive" ] || [ ! -f "$archive.stamp" ] || [ "$(cat "$archive.stamp")" != "$stamp" ] || exit 0
# Outside this folder, which the launcher copies for every test.
mkdir -p "$here/../.build"
work=$(mktemp -d "$here/../.build/native.XXXXXX")
trap 'rm -rf "$work"' EXIT
cp "$header" "$work/vela.h"
pids=
for source in "$here"/mac/*.m; do
    /usr/bin/clang -arch arm64 -std=gnu23 -O2 -fobjc-arc -fmodules -Wall -Wextra -Werror -Wno-deprecated-declarations \
        -I "$work" -c "$source" -o "$work/$(basename "$source" .m).o" &
    pids="$pids $!"
done
# Wait for all of them, because the trap removes the folder that they write into.
bad=
for pid in $pids; do wait "$pid" || bad=1; done
[ -z "$bad" ] || { echo "velashot: native/mac did not compile" >&2; exit 1; }
/usr/bin/ar rcs "$work/mac.a" "$work"/*.o
mv -f "$work/mac.a" "$archive"
printf '%s\n' "$stamp" > "$work/stamp"
mv -f "$work/stamp" "$archive.stamp"
