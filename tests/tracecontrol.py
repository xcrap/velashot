# A line on standard input must end a picture that would take minutes, of any kind,
# whether it waits there from the start or arrives in the middle.
import subprocess, sys, time

stage = sys.argv[1]


def start(*words):
    return subprocess.Popen([f"{stage}/run", stage, "stop", *words], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)


def line(run, want):
    got = run.stdout.readline()
    assert got.startswith(want), (want, got, run.stderr.read() if run.poll() is not None else "")
    return got.split()


waiting = start()
waiting.stdin.write("quit\n")
waiting.stdin.flush()
for kind in "plain", "wide", "shared":
    spent = int(line(waiting, "stopped")[1])
    assert spent < 3000, f"a {kind} picture ran for {spent} ms with a line waiting"
out, err = waiting.communicate(timeout=20)
assert waiting.returncode == 0, out + err

late = start("late")
for kind in "plain", "wide":
    line(late, "ready")
    time.sleep(0.3)
    sent = time.monotonic()
    late.stdin.write("seek 5\n")
    late.stdin.flush()
    line(late, "stopped")
    spent = time.monotonic() - sent
    assert spent < 2, f"a {kind} picture stopped {spent:.1f} s after the line"
out, err = late.communicate(timeout=20)
assert late.returncode == 0, out + err
