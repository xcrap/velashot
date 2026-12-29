# The library is no part of Velashot, so a machine without it must hear where it was
# looked for. With it, every setting has to give a clean picture.
import os, subprocess, sys

stage = sys.argv[1]
clean = {k: v for k, v in os.environ.items() if not k.startswith("BLOODSHOT_") and k != "VELASHOT_NO_GPU"}


def run(mode, **more):
    r = subprocess.run([stage + "/run", stage, *mode.split()], env={**clean, "BLOODSHOT_DENOISE": "oidn", **more}, capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


code, out, err = run("check", VELASHOT_NO_GPU="1")
assert code == 0 and out.startswith("missing: BLOODSHOT_DENOISE=oidn: VELASHOT_NO_GPU"), out + err

code, out, err = run("ready")
assert code == 0, out + err
if out.startswith("missing: ") and "none of these places" not in out and "no part for Metal" not in out:
    print("skipped: " + out)
    sys.exit(0)

# A chosen file is used or an error. It never falls back to another place.
code, away, err = run("ready", BLOODSHOT_OIDN_LIB="/nowhere/lib.dylib")
assert code == 0 and away.startswith("missing: ") and "BLOODSHOT_OIDN_LIB='/nowhere/lib.dylib'" in away, away + err

if out.startswith("missing: "):
    if "none of these places" in out:
        for place in ("/.local/opt/oidn/lib/", "/opt/homebrew/opt/open-image-denoise/lib/", "/Applications/Blender.app/"):
            assert place in out, out
    print("skipped: " + out)
    sys.exit(0)

for more in ({}, {"BLOODSHOT_DENOISE_QUALITY": "fast", "BLOODSHOT_DENOISE_AUX": "prefilter"},
             {"BLOODSHOT_DENOISE_QUALITY": "balanced", "BLOODSHOT_DENOISE_AUX": "noisy", "BLOODSHOT_DENOISE_F32": "1"}):
    code, out, err = run("check", **more)
    assert code == 0 and out.endswith("filter ok\n"), f"{more}: {out}{err}"
    print(out, end="")

code, out, err = run("check", BLOODSHOT_GPU_INFO="1", BLOODSHOT_DENOISE_QUALITY="balanced", BLOODSHOT_DENOISE_AUX="prefilter")
assert code == 0 and "aux=prefilter quality=balanced" in err, out + err
