"""Put test results on the GitHub check, including failures from child tools."""
import re
import subprocess
import sys

run = subprocess.run(sys.argv[1:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                     text=True, errors="replace")
print(run.stdout, end="")
lines = run.stdout.splitlines()
tests = [line.split()[1] for line in lines if re.fullmatch(r"ok\s+\w+", line)]
details = [s for s in lines if not re.match(r"^(ok\s|Missing \.build/)", s)]
summary = []
if tests:
    summary.append(("Reported ok before checking skips: " if run.returncode else "Passed: ") + ", ".join(tests))
if run.returncode:
    results = [s for s in details if re.search(r"frames match|frames passed|  max |^FAIL", s)]
    summary.extend(results)
    rest = [s for s in details if s not in results]
    summary.extend(rest[:12])
    if len(rest) > 12:
        summary.extend(rest[max(12, len(rest)-25):])
else:
    summary.extend(s for s in lines if re.search(
        r"Metal device|verified|frames match|frames passed|  max |GPU compiler|GiB free|of 14 frames|^ok:|staged files are still", s))
if summary:
    text = "\n".join(summary)[:7500]
    level = "error" if run.returncode else "notice"
    print(f"::{level}::" + text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A"))
sys.exit(run.returncode)
