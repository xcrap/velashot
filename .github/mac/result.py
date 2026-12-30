"""Match the owner's latest physical Mac result for the exact push."""
import json
import os
import subprocess
import sys
import time


def description(tree):
    files = subprocess.check_output(["git", "ls-tree", "--name-only", "HEAD:tests"], text=True)
    count = sum(name.endswith(".vel") for name in files.splitlines())
    return f"{count} tests, Metal readback, 12 CPU, 2 ray, 4 still and 14 sequence frames passed on tree {tree}"


def verified(statuses, owner, expected):
    # GitHub returns newest first. Never reuse a superseded success.
    for status in statuses:
        if status["context"] == "Velashot / physical Mac":
            return (status["state"] == "success" and (status.get("creator") or {}).get("login") == owner
                    and status["description"] == expected)
    return False


def check(expected):
    sha = os.environ["GITHUB_SHA"]
    repo = os.environ["GITHUB_REPOSITORY"]
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != sha:
        raise SystemExit("Checkout does not match the push")
    # The push and the status are separate requests. An ordinary push
    # without local results still gets the original hosted Mac job.
    for delay in (0, 3, 6, 9):
        time.sleep(delay)
        data = subprocess.check_output(["gh", "api", f"repos/{repo}/commits/{sha}/statuses?per_page=100"])
        if verified(json.loads(data), repo.split("/")[0], expected):
            return True
    return False


if __name__ == "__main__":
    tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], text=True).strip()
    expected = description(tree)
    if sys.argv[1:] == ["--description"]:
        print(expected)
    else:
        passed = check(expected)
        print(expected if passed else "No matching physical Mac result. Requesting a hosted Mac.")
        with open(os.environ["GITHUB_OUTPUT"], "a") as out:
            print("verified=" + str(passed).lower(), file=out)
