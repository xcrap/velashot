#!/bin/sh
# The short commands for one film: each is `velashot run FILM` with the flags that do it.
# usage: tools/film.sh COMMAND FILM [ARGS...], or ./velashot COMMAND FILM [ARGS...]
# From run_params, run_strip and their neighbors in Bloodshot's scripts/lib/render.sh.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
command=$1
shift
usage() {
    case "$command" in
        list) echo 'usage: velashot list [--names]   Every film, one line each' ;;
        params) echo 'usage: velashot params <film> [--set NAME=VALUE ...]   List current values as JSON' ;;
        inspect) echo 'usage: velashot inspect <film> <time> [flags]             JSON layout and timeline
Time: f34, 500ms or 1.5s.' ;;
        frame) echo 'usage: velashot frame <film> <time> <out.png> [flags]     Match the video shutter
Time: f34, 500ms or 1.5s. Use --samples 1 for a crisp frame.' ;;
        strip) echo 'usage: velashot strip <film> [out.png] [--frames 12] [--cols 4] [--set NAME=VALUE ...]
       [--around CUE [--pad 250ms]] [--from f34] [--to f154]  Includes the first and last displayed frame.' ;;
        beats) echo 'usage: velashot beats <film> [dir] [flags]   Stills at every beat and halfway to the next' ;;
        verify) echo 'usage: velashot verify <film> [flags]   Check every frame and the mix' ;;
        scout) echo 'usage: velashot scout <film> [--beat NAME] [flags]   Subject framing and motion as JSON' ;;
        proof) echo 'usage: velashot proof <film> <out-stem> --at 210,259,260,351 --size 800x734 --samples 1 [--scale 1] [--replay 260]
       Write <out-stem>.jpg and .json with frame hashes. Extra flags: velashot proof_slice --help' ;;
    esac
}
wrong() { usage >&2; exit 2; }
case "${1-}" in -h|--help) usage; exit 0 ;; esac
if [ "$command" = list ]; then
    case "$#:${1-}" in
        0:) ;;
        1:--names) exec "$root/velashot" films ;;
        *:-*) echo "velashot list: unknown flag '$1' (usage: velashot list [--names])" >&2; exit 2 ;;
        *) wrong ;;
    esac
    total=0
    for path in "$root"/*.vel; do
        # The first two sentences of the comment on top.
        about=$(awk '!/^\/\//{exit} {sub(/^\/\/ ?/, ""); s = s (NR > 1 ? " " : "") $0}
            END {n = split(s, part, /\. /); s = part[1]; if (n > 1) s = s ". " part[2]; sub(/\.$/, "", s); if (s != "") print s "."}' "$path")
        printf '  %-24s%s\n' "$(basename "$path" .vel)" "$about"
        total=$((total + 1))
    done
    printf '\n%d films. Name one: velashot render NAME out.mp4\n' "$total"
    exit
fi
[ "$#" -gt 0 ] || wrong
film=$1
shift
[ "$command" != proof ] || { [ "$#" -gt 0 ] || wrong; exec "$root/tools/run.sh" proof_slice "$film" "$@"; }
# A word that is no flag, and otherwise the usual place.
place() { case "${2-}" in ''|-*) mkdir -p "$root/.build"; echo "$root/.build/${film}_$1" ;; *) echo "$2" ;; esac; }
case "$command" in
    params) set -- --params --json "$@" ;;
    inspect) [ "$#" -gt 0 ] || wrong; at=$1; shift; set -- --dump-layout "$at" --json "$@" ;;
    frame)
        case "${2-}" in ''|-*) wrong ;; esac
        at=$1 out=$2; shift 2; set -- --still "$out" --at "$at" "$@" ;;
    strip) out=$(place strip.png "${1-}"); [ "$out" != "${1-}" ] || shift; set -- --strip "$out" "$@" ;;
    beats) out=$(place beats "${1-}"); [ "$out" != "${1-}" ] || shift; set -- --beats "$out" "$@" ;;
    verify) set -- --lint "$@" ;;
    scout) set -- --scout "$@" ;;
    *) echo "velashot: no film command '$command'" >&2; exit 2 ;;
esac
exec "$root/velashot" run "$film" "$@"
