#!/bin/bash
# Check the staged main tree on a physical Mac, then publish that exact
# commit and its test result. No runner service or Git hook is installed.
set -euo pipefail
stop() { echo "$*" >&2; exit 1; }
cd "$(dirname "$0")/.."
[[ $# = 1 && -n "$1" ]] || stop 'Usage: bash tools/ship-mac.sh "Commit message"'
[[ $(uname -sm) = "Darwin arm64" ]] || stop "Apple Silicon required."
repo=xcrap/velashot
case $(git remote get-url --push origin) in
    "git@github.com:$repo.git"|"https://github.com/$repo"|"https://github.com/$repo.git") ;;
    *) stop "Unexpected origin for $repo." ;;
esac
[[ $(gh api --hostname github.com user --jq .login) = "${repo%/*}" ]] || stop "Use the repository owner's GitHub account."
parent=$(git rev-parse HEAD)
tree=$(git write-tree)
[[ $tree != "$(git rev-parse 'HEAD^{tree}')" ]] || stop "Stage the changes first."
ready() {
    [[ $(git branch --show-current) = main && $(git rev-parse HEAD) = "$parent" &&
       $(git write-tree) = "$tree" && $(git ls-remote origin refs/heads/main | cut -f1) = "$parent" ]] ||
        stop "main, origin/main or the staged files changed."
    git diff --quiet || stop "Resolve unstaged changes first."
    git diff --cached --check
}
ready

for setting in ${!BLOODSHOT_@} ${!VELASHOT_@}; do unset "$setting"; done
export PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0 VELASHOT_TEST_JOBS=2
mkdir -p .build
export VELA="$PWD/.build/ci-vela/vela"
sh tools/checkout-vela.sh "$(dirname "$VELA")"
name=ship_$(date +%Y%m%d_%H%M%S)_$$
sh .github/mac/check.sh | tee ".build/$name.probe"
grep -q 'supportsRaytracing=1,' ".build/$name.probe" || stop "Ray tracing is required."
grep -qx 'Desktop session: 1' ".build/$name.probe" || stop "A desktop session is required."
if [[ ! -f .build/check/logs_base/main.txt || $(cat .build/check/logs_base/main.txt) != "$(git show :tools/frame-reference)" ]]; then
    sh tools/check.sh base
fi
sh tools/check.sh "$name"
(
    cd .build/check/clean
    ./velashot check write_it_plain
    umask 077
    sh .github/mac/test.sh commandsviewer workercontrol
)
[[ $(cat .build/check/clean/.build/checked-tree) = "$tree" ]] || stop "Missing complete test result for this tree."
ready
git commit -m "$1"
sha=$(git rev-parse HEAD)
[[ $(git rev-parse 'HEAD^{tree}') = "$tree" && $(git rev-parse HEAD^) = "$parent" ]] || stop "The commit changed."
summary=$(python3 -B .github/mac/result.py --description)
git push origin "$sha:refs/heads/main"
gh api --hostname github.com "repos/$repo/statuses/$sha" -f state=success \
    -f context='Velashot / physical Mac' -f description="$summary" --jq .description
