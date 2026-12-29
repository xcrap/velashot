"""Times reading and checking a project of 1,000 clips."""
import subprocess
import sys
import time

program = sys.argv[1] + ("/run" if len(sys.argv) < 3 else "/" + sys.argv[2])


def spend(rounds):
    start = time.perf_counter()
    subprocess.run([program, "--large", str(rounds)], check=True, stdout=subprocess.DEVNULL)
    return time.perf_counter() - start


few, many = spend(1), min(spend(11) for _ in range(2))
each = (many - few) / 10
print(f"1,000 clips: {each * 1000:.1f} ms to read and check")
assert each < 0.5
