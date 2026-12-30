"""Render matched 2D and 3D sequences and measure their spatial and temporal error."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess as sp
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
SCENES = {"copper_relay": [86, 87, 88, 89, 90, 91, 92], "celadon": [55, 56, 57, 58, 59]}


def rgb(path, size):
    with path.open("rb") as f:
        header = f.read(24)
    if (header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR"
            or struct.unpack(">II", header[16:]) != size):
        raise ValueError(f"{path}: missing PNG or wrong dimensions")
    pixels = sp.check_output(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", path,
                              "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    if len(pixels) != size[0] * size[1] * 3:
        raise ValueError(f"{path}: short frame")
    return pixels


def metrics(a, b, prev):
    if not a or len(a) != len(b):
        raise ValueError("two equally sized frames required")
    total = sq = peak = changed = temporal = 0
    for i, (x, y) in enumerate(zip(a, b)):
        d = x-y
        if d:
            total += abs(d)
            sq += d*d
            peak = max(peak, abs(d))
            changed += 1
        if prev:
            temporal += abs(d-(prev[0][i]-prev[1][i]))
    return dict(mae=total/len(a), rmse=math.sqrt(sq/len(a)), peak=peak, changed=changed,
                temporal_mae=temporal/len(a) if prev else None)


def measure(exe, cwd, folder, frames, size, is_vela):
    folder.mkdir()
    cmd = [exe, "--stills", folder, "--at", ",".join("f%d" % f for f in frames),
           "--size", "%dx%d" % size]
    if exe.name == "copper_relay":
        cmd += ["--samples" if is_vela else "--shutter-samples", "8"]
    if is_vela:
        cmd += ["--gpu"]
    start = time.monotonic()
    run = sp.run(["/usr/bin/time", "-lp", *cmd], cwd=cwd, stdout=sp.PIPE, stderr=sp.STDOUT,
                 text=True, timeout=600, env={**os.environ, "LC_ALL": "C"})
    elapsed = time.monotonic() - start
    (folder / "render.log").write_text(run.stdout)
    if run.returncode or re.search(r"--gpu:|--gpu changed nothing|fell back|fallback", run.stdout, re.I):
        raise ValueError(f"{exe} did not complete on GPU. See {folder}/render.log")
    if {p.name for p in folder.glob("*.png")} != {"f%d.png" % f for f in frames}:
        raise ValueError(f"Unexpected frame set in {folder}")
    rss = re.search(r"(\d+)\s+maximum resident set size", run.stdout)
    if not rss or int(rss[1]) <= 0:
        raise ValueError(f"Missing peak memory measurement for {exe}")
    return {"seconds": elapsed, "peak_rss_bytes": int(rss[1])}


def publish(results, report):
    data = json.dumps(report, indent=2) + "\n"
    (results / "report.json").write_text(data)
    template = Path(__file__).with_suffix(".html").read_text()
    # Inline the measurements so the viewer can open directly from disk.
    (results / "index.html").write_text(template.replace("__MEASUREMENTS__", data.replace("<", r"\u003c")))
    print("Inspect the frames in", results / "index.html")


def run(args):
    size = tuple(int(v) for v in args.size.split("x"))
    if len(size) != 2 or any(n % 2 or n < 16 or n > 7680 for n in size):
        raise ValueError("--size requires two even dimensions from 16 through 7680")
    if args.repeat < 1:
        raise ValueError("need at least one render")
    if os.getenv("VELASHOT_NO_GPU"):
        raise ValueError("VELASHOT_NO_GPU must be unset for this benchmark")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    results = Path(tempfile.mkdtemp(prefix="compare-", dir=out))
    print("Saving frames and report in", results, flush=True)
    report = {"size": size, "unit": "8-bit RGB", "repeat": args.repeat,
              "reference": args.bloodshot_revision, "cooldown_seconds": args.cooldown, "scenes": {}}
    failures = report["failures"] = []
    for name in dict.fromkeys(args.film or SCENES):
        frames = SCENES[name]
        ref = args.bloodshot.resolve() / name
        if not ref.is_file():
            raise ValueError(f"Missing compiled reference film {ref}")
        if args.velashot:
            candidate = args.velashot.resolve() / name
        else:
            sp.run([ROOT / "velashot", "build", name], cwd=ROOT, check=True)
            candidate = ROOT / ".build" / name
        if candidate.samefile(ref):
            raise ValueError("cannot compare a film with itself")
        d = results / name
        d.mkdir()
        scene = {"frames": {}, "engines": {}}
        report["scenes"][name] = scene
        engines = [("bloodshot", ref, ref.parent.parent), ("velashot", candidate, ROOT)]
        for label, exe, cwd in engines:
            scene["engines"][label] = {"sha256": hashlib.sha256(exe.read_bytes()).hexdigest(), "runs": []}
        for rep in range(args.repeat):
            for label, exe, cwd in engines[::(-1 if rep % 2 else 1)]:
                # Give the display GPU equal idle time before each launch.
                if args.cooldown:
                    time.sleep(args.cooldown)
                run = measure(exe, cwd, d / f"{label}-{rep}", frames, size, label == "velashot")
                scene["engines"][label]["runs"].append(run)
        previous = None
        for frame in frames:
            pair = tuple(rgb(d / f"{label}-0/f{frame}.png", size) for label, _, _ in engines)
            # Fail on a background-only render. Some Bloodshot Canvas
            # layouts lose their content when asked for a smaller stage.
            if name == "copper_relay" and any(max(pixels) < 150 for pixels in pair):
                raise ValueError(f"{name} f{frame} is missing the bright foreground. Use --size 1920x1080.")
            scene["frames"][frame] = metrics(*pair, previous)
            previous = pair
        for data in scene["engines"].values():
            data["median_seconds"] = statistics.median(r["seconds"] for r in data["runs"])
            data["peak_rss_bytes"] = max(r["peak_rss_bytes"] for r in data["runs"])
        candidate = scene["engines"]["velashot"]
        reference = scene["engines"]["bloodshot"]
        scene["speedup"] = reference["median_seconds"] / candidate["median_seconds"]
        scene["rss_ratio"] = candidate["peak_rss_bytes"] / reference["peak_rss_bytes"]
        values = list(scene["frames"].values())
        scene["mae"] = statistics.mean(v["mae"] for v in values)
        scene["temporal_mae"] = statistics.mean(v["temporal_mae"] for v in values[1:])
        scene["peak"] = max(v["peak"] for v in values)
        print(f'{name}  MAE {scene["mae"]:.4f}  peak {scene["peak"]}  temporal MAE {scene["temporal_mae"]:.4f}')
        for label, data in scene["engines"].items():
            print(f'  {label}  {data["median_seconds"]:.3f}s  peak RSS {max(r["peak_rss_bytes"] for r in data["runs"])/1048576:.1f} MiB')
        print(f'  speedup {scene["speedup"]:.3f}x  peak RSS ratio {scene["rss_ratio"]:.3f}')
        for key, threshold, minimum in (
            ("mae", args.max_mae, False), ("temporal_mae", args.max_temporal, False),
            ("peak", args.max_peak, False), ("speedup", args.min_speedup, True),
            ("rss_ratio", args.max_rss_ratio, False),
        ):
            if threshold is None:
                continue
            if (scene[key] < threshold if minimum else scene[key] > threshold):
                op = "below" if minimum else "above"
                failures.append(f"{name} {key} {scene[key]:.6g} {op} {threshold:g}")
    publish(results, report)
    for reason in failures:
        print("compare:", reason, file=sys.stderr)
    return int(bool(failures))


def limit(value):
    v = float(value)
    if not math.isfinite(v) or v < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative finite threshold")
    return v


def revision(value):
    if not re.fullmatch(r"[a-fA-F0-9]{7,40}", value):
        raise argparse.ArgumentTypeError("expected 7 to 40 hexadecimal digits")
    return value.lower()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bloodshot", required=True, type=Path, help="Bloodshot target directory with built films")
    parser.add_argument("--bloodshot-revision", type=revision, help="label the reference build with its Git SHA")
    parser.add_argument("--velashot", type=Path, help="use prebuilt films in DIR instead of building")
    parser.add_argument("--film", action="append", choices=list(SCENES), help="default both")
    parser.add_argument("--out", default=Path("target"), type=Path)
    parser.add_argument("--size", default="1920x1080")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--cooldown", type=limit, default=0, help="idle seconds before each engine launch, outside the timer")
    parser.add_argument("--max-mae", type=limit, default=255)
    parser.add_argument("--max-temporal", type=limit, default=510)
    parser.add_argument("--max-peak", type=limit, default=255)
    parser.add_argument("--min-speedup", type=limit, help="minimum Bloodshot / Velashot median time for every film")
    parser.add_argument("--max-rss-ratio", type=limit, help="maximum Velashot / Bloodshot peak process RSS for every film")
    try:
        return run(parser.parse_args())
    except (OSError, ValueError, sp.SubprocessError) as error:
        print("compare:", error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
