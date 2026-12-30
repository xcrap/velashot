"""Read-only tracker. The reference is the last inspected tip, not a parity claim."""
import argparse
import collections
import html
import json
import os
from pathlib import Path
import re
import sys
import urllib.request

REPO = "anomalyco/bloodshot"
URL = "https://github.com/" + REPO
SOURCE = "c3226e3b375bb0b9acabe508093c81f6b97066c8"
REFERENCE = Path(__file__).with_name("upstream-reference")


def sha(s):
    if not re.fullmatch("[0-9a-f]{40}", s):
        raise ValueError("expected a full commit ID")
    return s


def request(path):
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "Velashot-upstream"}
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
    req = urllib.request.Request("https://api.github.com/repos/" + REPO + "/" + path, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as reply:
        return json.load(reply)


def compare(base, get=request):
    # Resolve once so that a push during pagination cannot move the goalposts.
    head = sha(get("commits/HEAD")["sha"])
    span = sha(base) + "..." + head
    commits = []
    page = 1
    while True:
        response = get("compare/" + span + "?per_page=100&page=" + str(page))
        if response["status"] not in ("identical", "ahead") or response["behind_by"]:
            raise ValueError("Upstream history diverged. Inspect " + URL + "/compare/" + span)
        for c in response["commits"]:
            summary = c["commit"]["message"].split("\n")[0]
            m = re.match(r"[a-z]+\(([^)]+)\)", summary)
            commits.append({"sha": sha(c["sha"]), "area": m.group(1) if m else "other", "title": summary})
        if len(commits) >= response["ahead_by"] or not response["commits"]:
            break
        page += 1
    ids = {c["sha"] for c in commits}
    if (len(ids) != len(commits) or len(ids) != response["ahead_by"]
            or (head != base and head not in ids)):
        raise ValueError("Incomplete upstream history")
    return {"base": base, "head": head, "compare": URL + "/compare/" + span,
            "count": len(commits), "commits": commits}


def report(data):
    areas = collections.Counter(c["area"] for c in data["commits"])
    noun = "commit" if data["count"] == 1 else "commits"
    lines = ["## Bloodshot changes since " + data["base"][:8],
             "", f'[{data["count"]} {noun} to review]({data["compare"]}) through {data["head"][:8]}.',
             "This tracks new commits. Previously identified port work is listed in docs/COVERAGE.md.", ""]
    if areas:
        lines.extend([", ".join(f"{html.escape(k)} ({v})" for k,v in areas.most_common()), "", "<pre>"])
        lines.extend(c["sha"][:8] + "  " + html.escape(c["title"]) for c in data["commits"])
        lines.append("</pre>")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="compare from the original source audit")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--check", action="store_true", help="exit 1 for new commits, 2 for errors")
    args = parser.parse_args()
    data = compare(SOURCE if args.all else REFERENCE.read_text().strip())
    print(json.dumps(data, indent=2) if args.json else report(data))
    return int(args.check and data["count"] > 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, TypeError, ValueError) as e:
        print("Cannot check upstream:", e, file=sys.stderr)
        sys.exit(2)
