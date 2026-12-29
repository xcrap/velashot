#!/bin/sh
# Compile native/mac into native/mac.a, which host.link names. Vela's driver
# takes no Objective-C, so the launcher runs this first. Clang modules make
# every object ask the linker for the Apple frameworks it uses, and a film that
# calls none of them links none. Does nothing while the archive is up to date.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
header=$1
archive=$here/mac.a
stamp=$(cat "$0" "$header" "$here"/mac/*.[mh] "$here"/mac/shaders/* | /usr/bin/shasum | cut -c 1-40)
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
for pid in $pids; do wait "$pid" || { echo "velashot: native/mac did not compile" >&2; exit 1; }; done
/usr/bin/ar rcs "$work/mac.a" "$work"/*.o
mv -f "$work/mac.a" "$archive"
printf '%s\n' "$stamp" > "$work/stamp"
mv -f "$work/stamp" "$archive.stamp"
