# Films ask for layers through BLOODSHOT_AOV_DIR and BLOODSHOT_AOV. What a scene cannot
# give is said on standard error, once, and only when it was asked for by name.
import os, subprocess, sys, tempfile

stage = sys.argv[1]
clean = {k: v for k, v in os.environ.items() if not k.startswith("BLOODSHOT_")}


def draw(what, names, *more):
    with tempfile.TemporaryDirectory(dir=stage) as folder:
        # The folder itself is made by the renderer.
        env = {**clean, "BLOODSHOT_AOV_DIR": folder + "/a/b"}
        if names is not None:
            env["BLOODSHOT_AOV"] = names
        run = subprocess.run([stage + "/run", "draw", what, *more], env=env, capture_output=True, text=True)
        assert run.returncode == 0 and run.stdout.endswith("ok\n"), (what, names, run.stdout, run.stderr)
        return run.stderr


every = "albedo,normal,roughness,depth,diffuse,specular,id,volume,sky,transmittance,matte,light_groups,position,motion"
lobes = "aov: skipping diffuse/specular at denoise_passes=0\n"

assert draw("soft", None) == ""
plain = draw("soft", every)
assert plain.count("aov: skipping") == 1 and "volume,sky,transmittance,matte,group0" in plain, plain
assert draw("raw", None) == ""
assert draw("raw", " , ") == ""
assert draw("raw", "albedo,diffuse").count(lobes) == 1
assert draw("raw", every).count(lobes) == 1
assert draw("merge", "depth,albedo,diffuse") == ""
