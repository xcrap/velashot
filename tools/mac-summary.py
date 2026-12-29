"""Print selected fields from check-mac.sh. Never copy a log line into the report."""
from pathlib import Path
import re
import sys


PIN = "b79c94c54eda233a4d210d2919b6ad81de41c09b"
FILMS = ("write_it_plain", "release_day", "copper_relay")
FRAMES = ("gpu_big.png", "gpu_fur.png", "write_it_plain-f165", "write_it_plain-f630",
          "release_day-f41", "copper_relay-f92")
JOBS = (1, 2, 4, 6, 10)

# Only the labels on the right can appear in the report.
ERRORS = (
    (r"Run in a native Apple Silicon|This check needs an arm64", "Native Apple Silicon required"),
    (r"Unset VELASHOT_NO_GPU", "GPU disabled"),
    (r"Need at least 25 GiB|not started: only|No space left on device", "Insufficient disk space"),
    (r"The current account needs a Desktop|Run in a logged-in desktop", "Desktop session required"),
    (r"The selected FFmpeg lacks", "FFmpeg encoder unavailable"),
    (r"Metal ray tracing is required", "Metal ray tracing unavailable"),
    (r"No Metal device|Metal .* failed\.|Metal kernel was not found|Metal returned the wrong|Could not start Metal", "Metal probe failed"),
    (r"xcrun: error|Metal Toolchain|Could not build the host probe|xcode-select: error", "Xcode or Metal tools unavailable"),
    (r"existing sibling is not pinned Vela|Existing Vela checkout|Expected all 14 pinned", "Vela checkout or submodules"),
    (r"Clone on main|Local main differs|Unset Git|Tracked files have|candidate or baseline changed|CHANGED DURING|main changed during", "Git checkout or reference changed"),
    (r"fatal: .*clone|fatal: unable to access|Could not resolve host", "Git download failed"),
    (r"is older than the packages|[1-9][0-9]* calls that the GPU compiler", "Shader check failed"),
    (r"build failed, see|missing build result", "Film build failed"),
    (r"render failed, see|Render failed\. See", "Film render failed"),
    (r"GPU warning|--gpu:|--gpu changed nothing", "GPU warning or fallback"),
    (r"CPU frame changed|Expected 12 CPU frames", "CPU comparison failed"),
    (r"GPU frame outside tolerance|Wrong GPU frame size|wrong-sized RGB frame", "GPU comparison failed"),
    (r"Missing or unexpected frames|missing or changed reference frames", "Missing or changed frames"),
    (r"decoded 1080p frames in", "Benchmark clip verification failed"),
    (r"another check is running|Another check or benchmark", "Concurrent check"),
    (r"Permission denied|Operation not permitted", "Permission denied"),
)


def summary(lines, code):
    print(f"Velashot Mac {'FAIL' if code else 'PASS'} (exit {code})")
    tests = {p.stem for p in (Path(__file__).resolve().parents[1] / "tests").glob("*.vel")
             if re.fullmatch(r"[a-z0-9_]{1,48}", p.stem)}
    fields, frames, rates, picks = {}, {}, {}, {}
    failed, skipped, missing = set(), set(), set()
    reason = None
    for raw in lines:
        line = raw.rstrip("\n")
        if m := re.fullmatch(r"Main ([0-9a-f]{40})", line):
            fields["main"] = "Main " + m[1][:12]
        elif m := re.fullmatch(r"Frame reference ([0-9a-f]{40})", line):
            fields["reference"] = "Frame reference " + m[1][:12]
        elif m := re.fullmatch(r"Candidate ([0-9a-f]{40}), staged tree ([0-9a-f]{40})", line):
            fields["candidate"] = f"Candidate {m[1][:12]}  tree {m[2][:12]}"
        elif line == f"Vela {PIN}, all 14 submodules ready.":
            fields["vela"] = "Vela b79c94c and 14 submodules verified"
        elif m := re.fullmatch(r"Metal device (Apple M[1-9](?: Pro| Max| Ultra)?|Apple Paravirtual device), "
                               r"supportsRaytracing=([01]), Apple2=[01]", line):
            fields["gpu"] = m[1] + (" with ray tracing" if m[2] == "1" else " without ray tracing")
        elif line == "Metal compute verified (21 x 2 = 42).":
            fields["probe"] = "Metal compute verified"
        elif m := re.fullmatch(r"Resume: ([0-9]{1,4}) unchanged tests verified, ([0-9]{1,4}) to run", line):
            if int(m[1]) + int(m[2]) == len(tests):
                fields["resume"] = f"Resumed with {m[1]} previously passed tests, {m[2]} selected to rerun"
        elif m := re.fullmatch(r"(?:Test count|ok): ([0-9]{1,4}) of ([0-9]{1,4})", line):
            if 0 < int(m[2]) <= len(tests) and int(m[1]) <= int(m[2]):
                fields["count"] = f"Tests reporting ok {int(m[1])}/{int(m[2])}"
        elif line.startswith("Failed tests: "):
            failed.update(tests.intersection(line.partition(": ")[2].split(", ")))
        elif m := re.fullmatch(r"FAIL ([a-z0-9_]+)(?:: another run holds its stage)?", line):
            failed.update(tests.intersection([m[1]]))
        elif m := re.fullmatch(r"Test failure in .+, missing \['([a-z0-9_', ]+)'\]", line):
            missing.update(tests.intersection(m[1].split("', '")))
        elif m := re.fullmatch(r"(GPU or movie check skipped: |Check reported a skip in |Missing or stale test output: )"
                               r"\.build/test/([a-z0-9_]+)/(?:out|err|check)\.txt", line):
            if m[2] in tests:
                (missing if m[1].startswith("Missing") else skipped).add(m[2])
        elif line == "All 12 CPU frames match main byte for byte. Both GPU frames passed.":
            fields["cpu"] = "12 CPU frames identical to main, 2 ray-traced frames passed"
        elif line == "All 12 CPU frames match the reference byte for byte. Both GPU frames passed.":
            fields["cpu"] = "12 CPU frames identical to the reference, 2 ray-traced frames passed"
        elif line == "All four 1080p GPU comparisons passed.":
            fields["hd"] = "4 full HD GPU comparisons passed"
        elif m := re.fullmatch(r"All ([1-9][0-9]{0,2}) 1080p sequence frames passed\. Max channel difference ([01])\.", line):
            fields["series"] = f"{m[1]} full HD sequence frames passed, max channel difference {m[2]}"
        elif m := re.fullmatch(r"([a-z0-9_.-]+)  max ([0-9]{1,3})  mean ([0-9]{1,3}\.[0-9]{8})  "
                               r"([0-9]{1,7})/(6220800|921600) channels changed(?:, ([0-9]{1,7}) over 1)?", line):
            name, peak, mean, changed, size, over = m.groups()
            if m := re.fullmatch(r"sequence-([a-z_]+)-f([0-9]{1,4})", name):
                if m[1] in FILMS and (int(peak) > 1 or float(mean) >= 0.02):
                    fields["mismatch"] = f"Sequence mismatch in {m[1]} f{m[2]}, max {peak}, mean {mean}"
            if name in FRAMES and int(size) == (921600 if name == "gpu_fur.png" else 6220800):
                if 0 <= float(mean) <= int(peak) <= 255 and int(over or 0) <= int(changed) <= int(size):
                    frames[name] = f"{changed}/{size} changed, max {peak}, mean {mean}"
                    if over and int(over):
                        frames[name] += f", {over} over 1"
        elif m := re.fullmatch(r"([a-z_]+)  (1|2|4|6|10) jobs  "
                               r"(?:([0-9]{1,6}\.[0-9]{3}) s  )?([0-9]{1,5}\.[0-9]{2}) frames/s", line):
            film, jobs, seconds, fps = m.groups()
            if film in FILMS or film == "combined":
                if seconds:
                    rates[film, int(jobs)] = fps
                else:
                    picks[film] = f"{jobs} jobs at {fps} fps"
        elif m := re.fullmatch(r"Missing (git|python3|rustc|xcrun|clang|ffmpeg|ffprobe)\. Nothing installed\.", line):
            reason = "Missing " + m[1]
        elif code and not reason:
            reason = next((label for pattern, label in ERRORS if re.search(pattern, line)), None)

    for value in fields.values():
        print(value)
    for label, names in (("Failed", failed), ("Missing", missing), ("Skipped", skipped)):
        if names:
            print(f"{label} ({len(names)}) " + ", ".join(sorted(names)[:12]) + (" ..." if len(names) > 12 else ""))
    for name in FRAMES:
        if name in frames:
            print(name, frames[name])
    for film in FILMS + ("combined",):
        row = [f"{j}={rates[film, j]}" for j in JOBS if (film, j) in rates]
        if row or film in picks:
            print(film, "fps by jobs " + " ".join(row) if row else "",
                  "recommended " + picks[film] if film in picks else "")
    if code and reason:
        print("Error category", reason)


if __name__ == "__main__":
    if len(sys.argv) != 3 or not re.fullmatch("[0-9]{1,3}", sys.argv[2]) or int(sys.argv[2]) > 255:
        print("Usage: python3 -B tools/mac-summary.py DIR EXIT_CODE")
        sys.exit(2)
    try:
        path = Path(sys.argv[1]) / "run.log"
        if path.is_symlink() or not path.is_file():
            raise OSError
        with path.open(encoding="utf-8", errors="replace") as log:
            summary(log, int(sys.argv[2]))
    except OSError:
        print(f"Run log unavailable (check exit {int(sys.argv[2])})")
        sys.exit(1)
