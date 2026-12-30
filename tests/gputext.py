"""Binary equality of every glyph, advance, cluster, caret and run."""
import os
from pathlib import Path
import subprocess
import sys

stage = Path(sys.argv[1])
root = Path(os.environ["VELASHOT_ROOT"])
reference = (stage / "cpu.bin").read_bytes()
assert reference and (stage / "out.txt").read_text() == "gputext ok\n"
for forced in (True, False):
    name = "off.bin" if forced else "metal.bin"
    env = dict(os.environ)
    if forced:
        env["VELASHOT_NO_GPU"] = "1"
    result = subprocess.run([stage / "run", root, name, "--gpu"], cwd=stage, env=env,
                            capture_output=True, text=True, check=True, timeout=20)
    if forced:
        assert result.stderr.count("VELASHOT_NO_GPU turns the GPU off") == 1, result
    elif result.stdout.startswith("skipped: "):
        print(result.stdout.strip(), result.stderr.strip())
    else:
        assert (result.stdout, result.stderr) == ("gputext ok\n", ""), result
    assert (stage / name).read_bytes() == reference, name
