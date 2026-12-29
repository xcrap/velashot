# Handover: 2D drawing, effects and the film look on the GPU

For the person or agent who goes on with this work. State of 29 December 2026.

Velashot is a full port of [Bloodshot](https://github.com/anomalyco/bloodshot), a film renderer written in Blood, to [Vela](https://github.com/xcrap/vela), for Macs with Apple Silicon. The engine is complete, tested and on `main`. The path tracer and the simulations also run on the GPU with `--gpu`. This branch adds the rest: 2D drawing, layers, effects, stamps and the film look.

## Branches

| Branch | What | State |
| --- | --- | --- |
| `main` | The finished port | All 583 tests pass |
| `gpu2d` | Starts from `main`. The common ground of the work, and the looks `appleDarkBy` and `cinemaBy` on the GPU | All 584 tests pass |
| `wip/paint` | `gpucanvas`: who has the newest pixels of a canvas, the processor or the GPU. The kernels of the shutter | `gpucanvas` works and is tested, but no film uses it yet |
| `wip/look` | 39 more kernels for all other looks | They compile. Nothing calls them yet, so they may be wrong |
| `wip/effect` | Layers, blends, masks, blurs, effects, transitions | Most are right. Glow, matte spread and strong grain are wrong on the GPU |
| `wip/stamp` | Clouds, flare, comet, orb, shock wave | The shock wave is wrong on the GPU. The others are right at small sizes |
| `wip/sand` | Sand, snow, mud and jelly on the GPU, in `wip-sand/`. Bloodshot does not have this | Nearly finished, not part of the job unless the owner asks for it |

The four `wip` branches of this job start from `gpu2d`, and each changes its own files. Take them over one after the other, `wip/paint` first. Do not merge the generated `native/mac/shaders/solve_*.metal`: take either side and run `python3 native/mac/shaders/solve.py`, which writes them again.

## Set up

```sh
git clone --branch dev/0.8 https://github.com/xcrap/vela.git
(cd vela && git checkout b79c94c && git submodule update --init --recursive)
git clone https://github.com/xcrap/velashot.git
cd velashot && git switch gpu2d
sh tools/check.sh base
```

Vela needs Rust and builds itself the first time. Newer versions of Vela, up to at least 857cc90, cannot link very small programs that have a C file beside them (`_vx_retain` or `_vx_release` is undefined), and the tests `guide` and `launcher` fail with them. So stay with b79c94c until that is repaired.

For Bloodshot's own shaders, clone it into `.upstream/bloodshot` and check out `c3226e3`. Use it as reference only.

## Read first

1. [docs/port/gpu2d.md](docs/port/gpu2d.md): the plan, the rules, the numbers of the buffers, how a canvas is shared
2. The section "State" in [gpupaint.md](docs/port/gpupaint.md), [gpulook.md](docs/port/gpulook.md), [gpueffect.md](docs/port/gpueffect.md) and [gpustamp.md](docs/port/gpustamp.md): done, half done, next steps, what we learned
3. [docs/PORT.md](docs/PORT.md) and [ARCHITECTURE.md](ARCHITECTURE.md): rules for every package
4. [docs/port/gpusolve.md](docs/port/gpusolve.md) and the head of `native/mac/shaders/solve.py`: how loops of our packages become Metal kernels
5. `docs/primer.md` of Vela. The language is new, so trust it over habit

## Next steps

1. Take `wip/paint` into `gpu2d`. Let `film` use it for the shutter and for the bytes of a frame. In a 2D film these take more than half of the time.
2. Decide what happens when the GPU fails in the middle of a frame: the frame has to be drawn again on the CPU. A half-drawn picture must never get out.
3. Look, effect and stamp now copy whole canvases in and out, in one place of `gpulook`, `gpueffect` and `gpustamp`. Replace that by `gpucanvas`.
4. Repair the wrong kernels, finish the others, write `tests/gpueffect.vel` and `tests/gpustamp.vel`.
5. Shapes and text, then the painter of the stage.
6. Choose how many processes a 2D film gets with `--gpu`.

Frames a second at 1920x1080 with 8 samples and ten processes, on an M4 Pro:

| Film | On `main` | On `gpu2d` | Goal |
| --- | --- | --- | --- |
| Write It Plain | 25 | 25 | 100 |
| Release Day | 24 | 24 | 100 |
| Copper Relay | 8 to 9 | 50 | 60 |

When all of it is done, update README.md ("What is missing"), the table of packages in ARCHITECTURE.md, the row "Other parts of Bloodshot's Metal code" in docs/COVERAGE.md, and gpu2d.md, which becomes the overview. Then this file can go.

## Rules

- The CPU stays the default. Without `--gpu` every byte of a picture stays as it is. With it, no channel is off by more than 1 of 255. Write down each exception with its reason.
- A test of the GPU that prints `skipped` still counts as passed. Look for that word before you trust it.
- Commit a part when it is finished and tested. Name the files, no `git add -A`: Vela's compiler sometimes leaves files in the folder for a moment.
- Before a commit, stage the files and run `sh tools/check.sh NAME`. It tests exactly what is staged: all tests, the shaders against the packages, and 14 frames of the films. The 12 without `--gpu` must stay the same. `gpu_big.png` and `gpu_fur.png` differ from `main` since their look runs on the GPU: 96 of 6,220,800 and 6 of 921,600 values are off by 1.
- If several agents work at once, no two change the same files.

## Decisions for the owner

- Steam under a sky is about 5% too dark in our test, as probably in Bloodshot. A finer grid repairs most of it but differs from Bloodshot.
- Should the calmer water, `liquid.calm`, be on by default?
- The browser pages of `performance` need three npm packages: three, esbuild and gltf-validator.
- Velashot's own code has no LICENSE file yet. The README says MIT.
- Sand, snow and mud on the GPU: finish and add them, or not?

Never tried for real: listening to the sound, the preview with a mouse, two Macs that render together, Blender with a window, and Bloodshot itself beside it.
