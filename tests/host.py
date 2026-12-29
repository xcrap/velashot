"""Feeds standard input to host.line in pieces, and compares what it gives."""
import os
import subprocess
import sys
import time

run = os.path.join(sys.argv[1], "run")
env = dict(os.environ, VELASHOT_TEST_LINES="1")


def said(*pieces):
    p = subprocess.Popen([run], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
    for i, piece in enumerate(pieces):
        if i:
            time.sleep(0.05)
        p.stdin.write(piece)
        p.stdin.flush()
    out, _ = p.communicate(timeout=20)
    assert p.returncode == 0, p.returncode
    return out.decode().splitlines()


long = "! the line is too long"
cases = [
    ((b"",), ["! end"]),
    ((b"one\n\ntwo\n",), ["[one]", "[]", "[two]", "! end"]),
    ((b"one\ntwo",), ["[one]", "[two] cut", "! end"]),
    ((b"on", b"e\ntw", b"o\n"), ["[one]", "[two]", "! end"]),
    ((b"12345678\n123456789\nok\n",), ["[12345678]", long, "[ok]", "! end"]),
    # The line feed of a long line comes much later, and then not at all.
    ((b"123456789", b"x" * 200000, b"yz\nok\n"), [long, "[ok]", "! end"]),
    ((b"a\n1234567890", b"12345"), ["[a]", long, "! end"]),
    ((b"\xff\xfe\nok\n",), ["! expected UTF-8 text", "[ok]", "! end"]),
]
for pieces, want in cases:
    got = said(*pieces)
    assert got == want, (pieces[0][:20], got, want)
print("lines ok")
