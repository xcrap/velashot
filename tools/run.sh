#!/bin/sh
# Build a tool when one of its sources is newer, then run it.
# usage: tools/run.sh NAME [ARGS...]
# The tool is tools/NAME.vel. Its first argument is this checkout, and the ones
# after it are ARGS. Only the packages that it imports are copied beside it, so a
# build takes about a second, and a tool that is up to date starts at once.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
vela=${VELA:-$root/../vela/vela}
name=${1-}
# `lab`, `diff` and `review` are the three commands of tools/review.vel.
case "$name" in
    lab|diff) name=review; set -- review "$@" ;;
    review) case "${2-}" in lab|diff|review|-h|--help|"") ;; *) set -- review "$@" ;; esac ;;
    # Bloodshot's name.
    state-diff) name=state_diff; shift; set -- state_diff "$@" ;;
    # Short names for the flags of a film.
    list|params|inspect|frame|strip|beats|verify|scout|proof) exec "$root/tools/film.sh" "$@" ;;
esac
if [ -z "$name" ] || [ ! -f "$root/tools/$name.vel" ]; then
    # Bloodshot has these, and they have no tools/NAME.vel yet.
    case "$name" in
        measure|qa|probe|sheet|contact|review|rolls|score_sync|performance|state_diff|proof_slice|pictures|project)
            echo "velashot: '$name' is not ported to Vela yet, see docs/port/commands.md" >&2; exit 1 ;;
    esac
    echo "velashot: no tool named '$name'" >&2; exit 2
fi
shift
build=$root/.build/tools
binary=$build/$name
# The files that this tool is made of, one per line.
sources() {
    (cd "$root" && awk -v first="tools/$name.vel" '
        function follow(path,    line, part) {
            if (path in seen) return
            seen[path] = 1
            # json, scan and net come with the compiler.
            if ((getline line < path) < 0) return
            close(path)
            print path
            while ((getline line < path) > 0) {
                if (line ~ /^import /) { split(line, part, " "); imports[path] = imports[path] " " part[2] }
                else if (line !~ /^\/\// && line != "") break
            }
            close(path)
            n = split(imports[path], list, " ")
            for (i = 1; i <= n; i++) queue[++last] = "packages/" list[i] "/" list[i] ".vel"
        }
        BEGIN {
            follow(first)
            while (++next_ <= last) follow(queue[next_])
        }' | sort)
}
# Whether the binary is newer than everything it was made of.
fresh() {
    [ -x "$binary" ] && [ -f "$binary.sources" ] || return 1
    (cd "$root" && while read -r file; do
        [ -f "$file" ] && [ ! "$file" -nt "$binary" ] || exit 1
    done < "$binary.sources")
}
if ! fresh; then
    mkdir -p "$build"
    exec 9>"$build/.$name.lock"
    [ ! -x /usr/bin/lockf ] || /usr/bin/lockf -s -t 300 9 || { echo "velashot: another build of $name does not end" >&2; exit 1; }
    if ! fresh; then
        [ -x "$vela" ] || { echo "velashot: no Vela compiler at $vela (set VELA)" >&2; exit 1; }
        home=$(cd "$(dirname "$vela")" && pwd)
        header=$home/packages/vela/src/vela.h
        [ -f "$header" ] || header=$home/../packages/vela/src/vela.h
        "$root/native/build.sh" "$header"
        stage=$(mktemp -d "$build/stage.XXXXXX")
        trap 'rm -rf "$stage"' EXIT
        # The date of the binary has to be older than a change during the build.
        touch "$stage/began"
        sources > "$stage/sources"
        { cat "$stage/sources"; echo host.link; (cd "$root" && ls native/*.c native/mac.a); } > "$stage/all"
        while read -r file; do
            [ -f "$root/$file" ] || { echo "velashot: $name needs $file, which is missing" >&2; exit 1; }
            mkdir -p "$stage/$(dirname "$file")"
            cp "$root/$file" "$stage/$file"
        done < "$stage/all"
        # The prefix keeps a tool from shadowing the package it is named after.
        cp "$root/tools/$name.vel" "$stage/tool_$name.vel"
        (cd "$stage" && "$vela" build "tool_$name.vel" --native host.link -o binary) > "$stage/log" 2>&1 || { cat "$stage/log" >&2; exit 1; }
        touch -r "$stage/began" "$stage/binary"
        mv -f "$stage/all" "$binary.sources"
        mv -f "$stage/binary" "$binary"
        rm -rf "$stage"
        trap - EXIT
    fi
    exec 9>&-
fi
exec "$binary" "$root" "$@"
