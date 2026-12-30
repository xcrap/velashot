"""Check the real switch and force a failed GPU with the CPU reference available."""
import os
from pathlib import Path
import subprocess
import sys

stage = Path(sys.argv[1])
root = Path(__file__).resolve().parents[1]
available = "gpusand ok" in (stage / "out.txt").read_text()
for args in ([], ["switch"], ["switch", "--gpu"]):
    result = subprocess.run([stage / "run", root, *args], env={**os.environ, "VELASHOT_NO_GPU": "1"},
                            capture_output=True, text=True, check=True)
    if not args or "--gpu" in args:
        assert result.stderr.count("VELASHOT_NO_GPU turns the GPU off") == 1, result.stderr
    else:
        assert result.stderr == "", result.stderr
    assert (result.stdout == "switch ok\n" if args else result.stdout.startswith("skipped: ")), result.stdout
    if args and available:
        result = subprocess.run([stage / "run", root, *args], capture_output=True, text=True, check=True)
        assert (result.stdout, result.stderr) == ("switch ok\n", ""), result
