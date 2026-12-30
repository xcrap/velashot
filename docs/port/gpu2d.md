# 2D drawing, effects and the look on the GPU

See the [handover](../../HANDOFF.md) for checks on `main`.

Without `--gpu`, the CPU remains the reference. With it, a film that can draw its frame again shares pixels between the shutter, stage, effects, stamps, looks and movie encoder. The worker waits for completion before releasing a frame. If it loses pixels, it repeats the frame on the CPU. Callers outside a guard keep a CPU copy.

See [paint](gpupaint.md), [look](gpulook.md), [effects](gpueffect.md), [cloth](gpucloth.md), [lens cards](gpulens.md) and [stamps and codec](gpustamp.md) for the paths, exceptions and tests. Run the checks in [HANDOFF.md](../../HANDOFF.md) and inspect the GPU tests for skips.

On Apple Silicon, `./velashot test gpucloth gpulens gpucodec gpu2d` runs the three individual checks and two frames that combine them. The last test shades a cloth, develops and projects the result through a lens, then applies the codec. One frame combines block motion, torn rows, chroma shift, inversion and tube collapse. The other includes crunch and starvation. The test checks that each step ran on the GPU and compares the encoded pixels with a CPU frame. A separate process simulates a GPU failure after the codec and compares the entire replayed frame with the CPU result, bit for bit.

## GPU still sequences

With `--gpu --stills`, opaque RGB PNGs use one renderer by default. It reuses the loaded scene and Metal pipelines. An explicit `--jobs` keeps the worker split. Transparent plates, deep images, negatives and view sheets keep their existing paths.

The renderer packs sRGB scanlines on Metal, with the CPU rounding thresholds rounded up to the nearest representable float. For plain path tracing the resolved RGB buffer goes straight into a fresh GPU canvas after a finite-value check. This avoids populating a second full frame of doubles for readback. A failed GPU exposure is replayed before publication.

A single pending frame can compress while the next renders. The encoder uses independent row bands within one zlib stream. It writes through a temporary file in request order. Images over 32 MiB of raw scanlines compress synchronously to avoid the extra copy. `--json` also uses synchronous compression for per-frame timing. `./velashot test gpupaint` checks the queue limit, reuse of its input slot, PNG checksums, decompression and all RGB bytes against the CPU.

## Metal pipeline cache

Metal compute and sprite pipelines can reuse binary archives on later launches. The lookup includes the device, OS build, shader source and entry points, including linked intersection functions. Archives live under `~/Library/Caches/velashot/metal-v1` by default. `VELASHOT_METAL_CACHE` sets the parent of `velashot/metal-v1`. Set `VELASHOT_NO_CACHE=1` to bypass disk storage or `VELASHOT_ARCHIVE_LOG=1` to report hits and misses.

On a miss the renderer asks Metal to populate a new archive, saves it to a temporary file and reopens it. Metal must build the requested pipeline from that file with ordinary compilation disabled before the renderer publishes it by atomic rename. A rejected entry gets one fresh lookup. A failed build, write or verification gets one fresh archive attempt. If the cache remains unavailable, the renderer compiles normally. Only a successful lookup of an existing entry counts as a hit. With logging enabled, failed stages include the pipeline name and Metal or filesystem diagnostic.

`./velashot test gpupaint` checks all three shutter pipelines on a second launch. It also checks a valid archive containing the wrong function, corrupted bytes, a blocked rename, and subsequent reuse after repair.

## Mac validation

The [macOS 26 run](https://github.com/xcrap/velashot/actions/runs/52557593199) tested `a092a98`. The [Xcode 27 run](https://github.com/xcrap/velashot/actions/runs/52559948554) tested `1ebd1ad`. Both used Vela `b79c94c` and produced the same differences. All 22 targeted tests passed, including cloth, lens, codec, their combined frame, CPU replay and font shaping against Core Text. The generated shaders matched the source and the Metal compiler check found no suspect calls.

All 12 CPU PNGs matched `main` at `42de227` byte for byte. Four additional comparisons used 1920 × 1080 RGB, eight shutter samples and one worker. Each GPU frame ran in its own process. The CPU reference had Metal disabled.

| Film | Frame | Changed channels out of 6,220,800 | Largest difference | Mean absolute difference |
| --- | --- | ---: | ---: | ---: |
| Write It Plain | 165 | 0 | 0 | 0 |
| Write It Plain | 630 | 0 | 0 | 0 |
| Release Day | 41 | 0 | 0 | 0 |
| Copper Relay | 92 | 53 | 1 | 0.00000852 |

The Apple Paravirtual device supports Metal compute and lacks ray tracing. The two ray-traced frames, `gpu_big.png` and `gpu_fur.png`, and the full staged check still require a ray-capable Mac.

For the physical Mac check and worker timings, see [HANDOFF.md](../../HANDOFF.md#run-on-a-physical-mac).

## Reusing stage drawing

The film worker lends its read-only rig for a sequence or a single exposure. On a blank GPU canvas the stage compares consecutive drawing lists word for word, including the view, clips and text. It saves the pixels after the last complete unchanged command when at least three draws can be shared. Later samples restore those pixels and draw everything from the first changed item onward, in order. This also redraws any foreground covering a moving item. The camera, rig, canvas size and format must match. The current frame keeps its own look and each shutter sample keeps its time and weight.

Each worker holds at most one snapshot of 64 MiB and a key of up to 65,536 words. A changed prefix, failed frame or new rig invalidates reuse. Untracked canvases, external media and more complex drawing continue through the ordinary painter. A normal, untransformed layer of bounded boxes, masks and built-in text at full opacity can draw directly. Groups, mattes, filters, fades, blend modes and HDR ink keep their separate composite.

The canvas also skips a redundant clear before a full opaque fill and drops pending runs completely covered by a later opaque run. This applies to direct drawing as well as stages. The tests in `gpucanvas`, `gpuink`, `gpu2d` and `stage` exercise these paths.

## Where the time goes

One 1920 x 1080 frame with 8 shutter samples, one core of an M4 Pro:

| Film | Time | Most of it |
| --- | --- | --- |
| Write It Plain | 0.4 s | Adding the samples up 34 to 41%, clearing the canvas 12 to 22%, text 11%, fills and spans 20%, bytes for the movie 7 to 9% |
| Release Day | 0.4 s | |
| Copper Relay | 1.3 s | The look, about 90% |

With ten processes the first two render at about 25 frames a second and Copper Relay at 8. The goals with `--gpu` are 100 and 60. The times of single effects and looks are in [vector2d.md](vector2d.md) and [look.md](look.md).

## Parts

| Part | Packages | Library | Buffers |
| --- | --- | --- | --- |
| paint | `gpucanvas`, `gpupaint`, `gpuframe`, `gpustage` and calls in `film`, `canvas`, `draw`, `font`, `stagepaint` | `solve_paint` | 64 to 95 |
| look | `gpulook`, and the calls in `grade*`, `stagegrade`, `stagelens` | `solve_look` | 96 to 127 |
| effect | `gpueffect`, `gpulens` and calls in `layer`, `effect`, `transition` | `solve_effect` | 128 to 159 |
| stamp | `gpustamp` and calls in `stamp*` | `solve_stamp` | 160 to 191 |

Each part owns `native/mac/shaders/solve_NAME_core.metal` (kernels by hand), `solve_NAME_loops.py` (loops that `solve.py` takes from the packages) and the generated `solve_NAME.metal`. The effect library also includes `solve_effect_lens_core.metal`. The generator tracks both sources and checks kernel names and argument limits. Only `paint` changes `solve.py`, `solve_core.metal`, `gpusolve` and `native/mac/*.m`. The others ask it.

## Rules

1. **The CPU stays the default and the reference.** Without `--gpu` every byte is as before. A kernel does what our package does, with its formulas, seeds and order. Prefer a loop that `solve.py` translates over one by hand. Read Bloodshot's shader for the way it splits the work.
2. **The same picture.** After encoding, no channel of a test picture is off by more than 1 of 255, and the mean is below 0.02. Grain and noise come from whole numbers, so they have the same pattern. Write down every exception with its reason.
3. **One switch.** `gpusolve.wanted()` says whether to try. If anything fails, the CPU does the work and `gpusolve.leave` says why, once.
4. **No stale pixels.** While the GPU has the newest pixels of a canvas, code that does not know about it must not see old ones. See below.
5. **Measure first and last.** A part goes to the GPU only where it is faster, including the way there and back, also for small areas. Give times for one picture, and for a movie with all processes.
6. **Apple's compiler** gets some calls wrong. Run `python3 native/mac/shaders/farcalls.py`, which must find none.
7. **Tests.** `tests/gpuNAME.vel` compares both processors on every kernel and says so if the Mac has no GPU. The existing tests keep passing without `--gpu`.

## Who has the newest pixels

`gpucanvas` keeps a twin of a canvas or a plate in a buffer. It has the same words as the array, header included, each with 32 bits: word i of the buffer is word i of the array. So a loop with `c[8 + i * 3]` translates as it is. Word 7, the look of a stage, is always 0 there.

| Function | Meaning |
| --- | --- |
| `bring(c) -> Result<u64>` | The number of a buffer with the newest pixels. It does not wait for the GPU |
| `touched(mut c)` | A kernel wrote to that buffer |
| `there(c) -> bool` | The GPU has the newest pixels, or the canvas is new and black. If not, the way there may cost more than a small job |
| `settle(c)` | Bring the pixels back now. This is only for speed |
| `erase(mut c) -> bool` | Black, or clear on a plate, without looking at the pixels. False if the CPU has to do it |

While the GPU has the newest pixels, the memory pages of the array are locked. Code that reads or writes a pixel, in a package or in a film, stops there, the pixels come back, and it goes on. So nobody has to call `settle`. [gpupaint.md](gpupaint.md) explains it.

- Make canvases with `canvas.make` and plates with `canvas.plate(width, height, stageW, stageH)`, not with `array()`. Other arrays work too, but their pixels go there and back each time.
- The buffer goes back by itself when the array ends.
- `gpusolve.run` does not wait for the GPU. `take`, `held`, and a `load` or `room` for a buffer that is still in use do. An error of the GPU itself comes from the next call that waits.
- `gpusolve.fresh(slot, words)` gives an empty buffer without waiting. Call it before `load` for a list or a table that belongs to one step.
- Put all steps of one effect into one `run`. Either all of them go to the GPU or none, so the CPU can still do the work when it fails.

Outside guarded frames the other parts can still use `gpusolve.load` and `take`. Two-channel mattes and other layouts with different headers also use separate buffers.
