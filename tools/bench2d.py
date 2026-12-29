"""Time the films built by a successful sh tools/check.sh NAME, without rebuilding.

Run python3 -B tools/bench2d.py --out "$HOME/Desktop" [--repeat 3].
Wall time includes starting workers, drawing and encoding, but excludes ffprobe.
"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess as sp
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / ".build/check"
WORK = CHECK / "clean"
FILMS = {"write_it_plain": (60, 180), "release_day": (60, 180), "copper_relay": (0, 150)}
JOBS = (1, 2, 4, 6, 10)
WARNING = re.compile(r"--gpu:|--gpu changed nothing|\b(skipped|not checked|fallback|fell back)\b", re.I)


def measure(target, film, jobs, trial):
    first, stop = FILMS[film]
    clip = target / f"{film}-{jobs}-{trial}.mp4"
    log = clip.with_suffix(".log")
    cmd = [f"./.build/{film}", "--render", clip, "--gpu", "--from", f"f{first}", "--to", f"f{stop}",
           "--size", "1920x1080", "--samples", "8", "--jobs", str(jobs), "--no-audio", "--no-verify"]
    # Inherited render settings such as temporal merge can force a single worker.
    env = {k: v for k, v in os.environ.items() if not k.startswith("BLOODSHOT_")}
    print(f"Rendering {clip.name}", flush=True)
    with log.open("xb") as output:
        start = time.monotonic()
        result = sp.run(cmd, cwd=WORK, env=env, stdout=output, stderr=sp.STDOUT)
        elapsed = time.monotonic() - start
    if result.returncode:
        raise SystemExit(f"Render failed. See {log}")
    if WARNING.search(log.read_text(errors="replace").replace(str(clip), "")):
        raise SystemExit(f"GPU warning, fallback or skipped work. See {log}")

    probe = sp.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                    "-show_entries", "stream=width,height,nb_read_frames", "-of", "csv=p=0", clip],
                   text=True, capture_output=True)
    if probe.returncode or probe.stderr or probe.stdout.strip() != f"1920,1080,{stop-first}":
        raise SystemExit(f"Expected {stop-first} decoded 1080p frames in {clip}. "
                         f"ffprobe returned {probe.stdout.strip()} {probe.stderr.strip()}")
    fps = (stop - first) / elapsed
    print(f"{film}  {jobs} jobs  {elapsed:.3f} s  {fps:.2f} frames/s", flush=True)
    return dict(film=film, jobs=jobs, trial=trial, clip=clip.name, seconds=elapsed, fps=fps)


def summarize(runs):
    # For one common job count, compare the total time for all three clips.
    total = dict.fromkeys(JOBS, 0.0)
    rates = {}
    frames = 0
    for film, (first, stop) in FILMS.items():
        rates[film] = {}
        frames += stop - first
        for jobs in JOBS:
            seconds = statistics.median(r["seconds"] for r in runs
                                        if r["film"] == film and r["jobs"] == jobs)
            rates[film][jobs] = (stop - first) / seconds
            total[jobs] += seconds
    rates["combined"] = {jobs: frames / seconds for jobs, seconds in total.items()}
    picks = {name: min(j for j in JOBS if row[j] >= max(row.values()) * 0.98)
             for name, row in rates.items()}
    return rates, picks


def benchmark(target, repeat, tree):
    data = dict(tree=tree, resumed=(WORK / ".build/resumed-tree").is_file(), size="1920x1080", samples=8, frames_end_exclusive=FILMS, jobs=JOBS,
                repeat=repeat, runs=[])
    report = target / "timings.json"
    print(f"Keeping clips, logs and measurements in {target}", flush=True)
    for i in range(repeat):
        # Rotate the first job count across repeats to vary warm-up order.
        start = i % len(JOBS)
        for film in FILMS:
            for jobs in JOBS[start:] + JOBS[:start]:
                data["runs"].append(measure(target, film, jobs, i + 1))
                report.write_text(json.dumps(data, indent=2) + "\n")

    rates, picks = summarize(data["runs"])
    data.update(fps_from_median_seconds=rates, recommended_jobs=picks,
                rule="Fewest jobs reaching 98% of peak fps. Combined uses the sum of median times.")
    report.write_text(json.dumps(data, indent=2) + "\n")
    print(data["rule"])
    for name, jobs in picks.items():
        print(f"{name}  {jobs} jobs  {rates[name][jobs]:.2f} frames/s")
    print(f"Saved {report}. No defaults changed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="parent directory outside the project")
    parser.add_argument("--repeat", type=int, default=1, help="passes per film and job count")
    args = parser.parse_args()
    out = args.out.expanduser().resolve()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if ROOT == out or ROOT in out.parents:
        parser.error("--out must be outside the project")
    if os.environ.get("VELASHOT_NO_GPU") not in (None, "", "0"):
        raise SystemExit("VELASHOT_NO_GPU disables this benchmark")
    if not shutil.which("ffprobe"):
        raise SystemExit("ffprobe is required to verify the rendered clips")

    # Keep check.sh from moving clean during a measurement.
    lock = CHECK / ".lock"
    if not lock.is_file():
        raise SystemExit("Run sh tools/check.sh NAME first")
    with lock.open("rb") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another check or benchmark is running")
        mark = WORK / ".build/checked-tree"
        if os.environ.get("VELASHOT_RESUME") == "1" and not mark.is_file():
            mark = WORK / ".build/resumed-tree"
        if not mark.is_file():
            raise SystemExit("Run a full sh tools/check.sh NAME first")
        tree = mark.read_text().strip()
        staged = sp.run(["git", "write-tree"], cwd=ROOT, text=True, stdout=sp.PIPE)
        if staged.returncode or not tree or staged.stdout.strip() != tree:
            raise SystemExit("The staged tree differs from the checked build. Run sh tools/check.sh NAME")
        for film in FILMS:
            binary = WORK / ".build" / film
            if not binary.is_file() or not os.access(binary, os.X_OK):
                raise SystemExit(f"Missing executable {binary}. Run sh tools/check.sh NAME first")
        out.mkdir(parents=True, exist_ok=True)
        benchmark(Path(tempfile.mkdtemp(prefix="velashot-bench-", dir=out)), args.repeat, tree)


if __name__ == "__main__":
    try:
        main()
    except OSError as error:
        raise SystemExit(str(error))
