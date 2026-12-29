#!/bin/bash
# Works from any checkout, including when read directly from a fetched Git object.
set -euo pipefail
umask 077
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:/Applications/Codex.app/Contents/Resources"
stop() { echo "$*" >&2; exit 1; }
usage() { echo "Usage: ./Velashot.command [--resume] [--ssh PROFILE | --cloud ENV_ID ED25519_BASE64] [--copy] [--send REPORT_DIR]"; }

# Validate the shape before cloning. mac-check checks the destination itself.
args=("$@")
if [ "${1:-}" = --resume ]; then shift; fi
remote=no
case "${1:-}" in
    --help|-h) usage; exit 0 ;;
    --ssh) [ "$#" -ge 2 ] || { usage; exit 2; }; remote=yes; shift 2 ;;
    --cloud) [ "$#" -ge 3 ] || { usage; exit 2; }; remote=yes; shift 3 ;;
    ""|--copy) ;;
    *) usage; exit 2 ;;
esac
if [ "${1:-}" = --copy ]; then shift; fi
retry=no
if [ "$#" -ne 0 ]; then
    [ "$remote" = yes ] && [ "$#" = 2 ] && [ "$1" = --send ] || { usage; exit 2; }
    retry=yes
    # Keep a relative report path valid after switching directories.
    args[${#args[@]}-1]=$(cd "$2" && pwd)
fi
[ "$(uname -sm)" = "Darwin arm64" ] || stop "Open Terminal on your Apple Silicon Mac."
[ -z "${GIT_DIR:-}${GIT_WORK_TREE:-}${GIT_INDEX_FILE:-}" ] || stop "Use a fresh Terminal window."

url=https://github.com/xcrap/velashot.git
base="$HOME/Velashot-Mac-check"
project="$base/velashot"
if [ ! -e "$base" ] && [ ! -L "$base" ] && [ "$retry" = no ]; then
    git clone --branch main "$url" "$project"
    git -C "$project" config --local user.email 828596+xcrap@users.noreply.github.com
    git -C "$project" switch gpu2d-mac-ci
    git -C "$project" config --local velashot.macCheck true
fi
[ -d "$project/.git" ] && [ ! -L "$base" ] && [ ! -L "$project" ] ||
    stop "Expected a dedicated checkout in $project. Left it alone."
cd "$project"
changes=$(git status --porcelain)
[ "$(git config --local --get velashot.macCheck)" = true ] &&
    [ "$(git remote get-url origin)" = "$url" ] &&
    [ "$(git symbolic-ref --short HEAD)" = gpu2d-mac-ci ] &&
    [ -z "$changes" ] || stop "The dedicated checkout changed. Left it alone."
if [ "$retry" = no ]; then
    git pull --ff-only origin gpu2d-mac-ci
    [ "$(git rev-parse HEAD)" = "$(git rev-parse FETCH_HEAD)" ] || stop "Local changes found. Stopping."
fi
# Bash 3.2 with nounset needs an explicit branch for an empty argument list.
if [ "${#args[@]}" = 0 ]; then exec ./mac-check; fi
if [ "$remote" = yes ]; then
    echo "Only a short summary goes to the Codex workspace. Logs and movies stay on your Mac."
fi
exec ./mac-check "${args[@]}"
