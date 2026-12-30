# The shader must be what the packages give, a package that cannot be translated
# must be named, and a machine without a GPU gets a reason, not a picture.
import os, shutil, subprocess, sys, tempfile

stage = sys.argv[1]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
shaders = "native/mac/shaders"

run = subprocess.run([sys.executable, f"{root}/{shaders}/translate.py", "--check"], capture_output=True, text=True)
assert run.returncode == 0, run.stdout + run.stderr

with tempfile.TemporaryDirectory(dir=stage) as copy:
    shutil.copytree(f"{root}/packages", f"{copy}/packages")
    shutil.copytree(f"{root}/{shaders}", f"{copy}/{shaders}")
    path = f"{copy}/packages/tracewide/tracewide.vel"
    text = open(path).read()
    mark = "fn finite(x: f64) -> bool {\n"
    assert mark in text, "tracewide.finite is gone: choose another function here"
    with open(path, "w") as f:
        f.write(text.replace(mark, mark + '    print("no such thing on a GPU")\n'))
    check = subprocess.run([sys.executable, f"{copy}/{shaders}/translate.py", "--check"], capture_output=True, text=True)
    assert check.returncode == 1, "an old shader went unnoticed"
    made = subprocess.run([sys.executable, f"{copy}/{shaders}/translate.py"], capture_output=True, text=True)
    assert made.returncode == 0 and "print" in made.stderr, made.stderr
    first = open(f"{copy}/{shaders}/wide.metal").readline()
    assert first.startswith("// stale: ") and "print" in first, first

# The native part alone, as the launcher's tests copy it, builds with the shader it has.
with tempfile.TemporaryDirectory(dir=stage) as copy:
    shutil.copytree(f"{root}/{shaders}", f"{copy}/{shaders}")
    before = open(f"{copy}/{shaders}/wide.metal").read()
    alone = subprocess.run([sys.executable, f"{copy}/{shaders}/translate.py"], capture_output=True, text=True)
    assert (alone.returncode, alone.stdout, alone.stderr) == (0, "", ""), alone.stdout + alone.stderr
    assert open(f"{copy}/{shaders}/wide.metal").read() == before, "a shader without its packages changed"

run = subprocess.run([stage + "/run"], env={**os.environ, "VELASHOT_NO_GPU": "1"}, capture_output=True, text=True)
assert run.returncode == 0, run.stderr
assert run.stdout.startswith("skipped: VELASHOT_NO_GPU"), run.stdout

if not open(stage + "/out.txt").read().startswith("skipped"):
    run = subprocess.run([stage + "/run", stage, "stop", "--gpu"], input="next\n", capture_output=True, text=True)
    assert run.returncode == 0 and run.stdout.endswith("stop ok\n"), run.stdout + run.stderr

# Exercise the native split and replay rules without provoking a real GPU
# timeout. The frame includes an untouched border and three words per pixel.
pace = r"""
#include "wide_pace.h"
#include <assert.h>

int main(void) {
    assert(wide_segments(true, 63) == (512u << 20));
    assert(wide_segments(true, 64) == (16u << 20));
    assert(wide_segments(true, 256) == (4u << 20));
    assert(wide_segments(true, 1024) == (1u << 20));
    assert(wide_segments(false, 0) == (2u << 20));
    assert(wide_segments(false, 1) == (512u << 10));
    assert(wide_segments(false, 64) == (256u << 10));
    assert(wide_segments(false, 256) == (128u << 10));
    assert(wide_segments(false, 1024) == (64u << 10));
    struct WideQueue q = {.cap = 512 * 512};
    wide_observe(&q, true, 0, q.cap, 0.4);
    assert(q.cap == 512 * 512);
    wide_observe(&q, true, 64, q.cap, 0.5);
    assert(q.cap == 512 * 256);
    wide_observe(&q, true, 64, q.cap, 0.48);
    assert(q.saturated && q.cap == 512 * 256);
    q = (struct WideQueue){.cap = 512 * 512};
    wide_observe(&q, false, 1, 12000, 2.0);
    assert(q.cap == 4096);

    static uint32_t frame[511][513][3];
    memset(frame, 0xff, sizeof frame);
    struct WideTile tile = {1, 1, 511, 509};
    assert(wide_retry(&q, tile, &frame[0][0][0], 513, 3));
    while (q.count) {
        struct WideTile t = q.tiles[--q.count];
        if (wide_split(&q, t, false)) continue;
        assert(t.w && t.h && t.w <= 16 && t.h <= 16);
        assert(t.x + t.w <= 512 && t.y + t.h <= 510);
        for (unsigned y = t.y; y < t.y + t.h; ++y)
            for (unsigned x = t.x; x < t.x + t.w; ++x)
                for (unsigned k = 0; k < 3; ++k)
                    assert(frame[y][x][k]++ == 0);
    }
    for (unsigned y = 0; y < 511; ++y)
        for (unsigned x = 0; x < 513; ++x)
            for (unsigned k = 0; k < 3; ++k)
                assert(frame[y][x][k] == (x && y && x < 512 && y < 510 ? 1 : UINT32_MAX));
    assert(q.retries == 1);
    assert(!wide_split(&q, (struct WideTile){0, 0, 16, 16}, true));
    for (unsigned i = 1; i < 64; ++i) {
        assert(wide_split(&q, tile, true));
        q.count = 0;
    }
    assert(!wide_retry(&q, tile, &frame[0][0][0], 513, 3));
    assert(q.retries == 64 && q.count == 0 && frame[1][1][0] == 1);
}
"""
with tempfile.TemporaryDirectory(dir=stage) as copy:
    subprocess.run(["/usr/bin/clang", "-std=c11", "-Wall", "-Wextra", "-Werror",
                    "-I", root + "/native/mac", "-x", "c", "-", "-o", copy + "/pace"],
                   input=pace, text=True, check=True)
    subprocess.run([copy + "/pace"], check=True)
