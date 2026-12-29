"""Smaller Mac CI check. Run from the candidate checkout with --gpu if Metal works."""
import argparse
import os
from pathlib import Path
import re
import struct
import subprocess as sp
import tempfile


PLAIN = ("f165", "f270", "f420", "f630", "f955", "f1355", "f1650", "f2045", "f2200")
SIZES = {name + ".png": (960, 540) for name in PLAIN}
SIZES.update({"relay.png": (1920, 1080), "cup.png": (640, 360), "rd41.png": (960, 540)})
STILLS = (("write_it_plain", 165), ("write_it_plain", 630), ("release_day", 41), ("copper_relay", 92))


def run(root, *args, env=None):
    print("+", *args, flush=True)
    p = sp.run(args, cwd=root, env=env, stdout=sp.PIPE, stderr=sp.STDOUT, text=True, errors="replace")
    print(p.stdout, end="", flush=True)
    p.check_returncode()
    if "--gpu" in args:
        for line in p.stdout.splitlines():
            if re.search(r"--gpu:|--gpu changed nothing|\b(warning|skipped|not checked|fallback)\b", line, re.I):
                raise RuntimeError(f"GPU warning or skipped work: {line[:240]}")
    return p.stdout.strip()


def cpu(root, output):
    # As in tools/check.sh. Build one at a time to keep memory use down.
    for film in ("write_it_plain", "copper_relay", "celadon", "release_day"):
        log = run(root, "./velashot", "build", film)
        binary = root / ".build" / film
        # macOS may print /var instead of its physical path /private/var.
        if not log or Path(log.splitlines()[-1]).resolve() != binary.resolve() or not os.access(binary, os.X_OK):
            raise SystemExit(f"Missing build result for {film}")
    output.mkdir()
    run(root, "./.build/write_it_plain", "--stills", output, "--at", ",".join(PLAIN),
        "--size", "960x540", "--samples", "2", "--jobs", "5")
    run(root, "./.build/copper_relay", "--still", output / "relay.png", "--at", "f92")
    run(root, "./.build/celadon", "--still", output / "cup.png", "--at", "f57",
        "--size", "640x360", "--spp", "16", "--jobs", "4")
    run(root, "./.build/release_day", "--still", output / "rd41.png", "--at", "f41",
        "--size", "960x540", "--samples", "2", "--jobs", "4")
    names = {p.name for p in output.glob("*.png")}
    if names != SIZES.keys():
        raise SystemExit(f"Missing or unexpected CPU frames in {output}: {names ^ SIZES.keys()}")


def png(path, size):
    data = path.read_bytes()
    header = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + struct.pack(">II", *size) + b"\x08\x02"
    if not data.startswith(header) or not data.endswith(b"\0\0\0\0IEND\xaeB\x60\x82"):
        raise SystemExit(f"Invalid or wrong-sized CPU frame {path}")
    return data


def rgb(path):
    # film.store writes P6 with the same RGB bytes as PNG, so CI needs no decoder.
    data = path.read_bytes()
    header = b"P6\n1920 1080\n255\n"
    if not data.startswith(header) or len(data) != len(header) + 1920 * 1080 * 3:
        raise RuntimeError(f"Invalid or wrong-sized RGB frame {path.name} ({len(data)} bytes)")
    return data[len(header):]


def compare_gpu(root, temp, film, frame):
    stem = f"{film}-f{frame}"
    a, b = temp / (stem + "-cpu.ppm"), temp / (stem + "-gpu.ppm")
    flags = ("--at", f"f{frame}", "--size", "1920x1080", "--samples", "8", "--jobs", "1")
    # Keep the paired reference CPU-only. Each GPU still gets its own process,
    # so film.noteGpu can flag zero dispatches or fallback for this frame alone.
    run(root, f"./.build/{film}", "--still", a, *flags, env=dict(os.environ, VELASHOT_NO_GPU="1"))
    run(root, f"./.build/{film}", "--still", b, "--gpu", *flags)
    cpu_pixels, gpu_pixels = rgb(a), rgb(b)
    peak = total = changed = over = worst = 0
    for i, (x, y) in enumerate(zip(cpu_pixels, gpu_pixels)):
        if x != y:
            diff = abs(x - y)
            if diff > peak:
                peak, worst = diff, i
            total += diff
            changed += 1
            over += diff > 1
    count = len(cpu_pixels)
    print(f"{stem}  max {peak}  mean {total / count:.8f}  {changed}/{count} channels changed, {over} over 1", flush=True)
    if peak > 1 or total * 50 >= count:
        pixel, channel = divmod(worst, 3)
        row, col = divmod(pixel, 1920)
        raise RuntimeError(f"GPU frame outside tolerance at x={col} y={row} {'RGB'[channel]}, "
                           f"CPU={cpu_pixels[worst]} GPU={gpu_pixels[worst]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="require the 2D GPU checks")
    args = parser.parse_args()
    os.environ["VELA"] = str(Path(os.environ["VELA"]).resolve(strict=True))
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if args.gpu and os.environ.get("VELASHOT_NO_GPU", "0") not in ("", "0"):
        raise SystemExit("VELASHOT_NO_GPU disables the requested GPU checks")
    root = Path.cwd()
    temp = Path(tempfile.mkdtemp(prefix="frames-", dir=os.environ["RUNNER_TEMP"])).resolve()
    base = temp / "main"
    base.mkdir()
    commit = run(root, "git", "rev-parse", "--verify", "main^{commit}")
    archive = sp.check_output(["git", "archive", "--format=tar", commit])
    sp.run(["tar", "-xf", "-", "-C", base], input=archive, check=True)
    reference, candidate = temp / "reference", temp / "candidate"
    cpu(base, reference)
    cpu(root, candidate)
    failures = []
    for name, size in SIZES.items():
        if png(reference / name, size) != png(candidate / name, size):
            failures.append(f"CPU frame changed since main: {name}")
    if not failures:
        print(f"All {len(SIZES)} CPU frames match main byte for byte.")
    if args.gpu:
        passed = 0
        for film, frame in STILLS:
            try:
                compare_gpu(root, temp, film, frame)
                passed += 1
            except (OSError, sp.CalledProcessError, RuntimeError) as error:
                failures.append(f"{film}-f{frame}: {error}")
        if passed == len(STILLS):
            print(f"All {passed} 2D GPU frames passed.")
        else:
            print(f"{passed} of {len(STILLS)} 2D GPU frames passed.")
    else:
        print("CPU only. No GPU frames were tested.")
    if failures:
        raise SystemExit("\n".join(f"FAIL {message}" for message in failures))


if __name__ == "__main__":
    main()
