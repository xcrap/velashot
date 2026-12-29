# Layers and effects on the GPU

## State

Written for whoever goes on with this part, on any Mac. The job is part "effect" of [gpu2d.md](gpu2d.md): put layers, blends, masks, effects, transitions and the painter of the stage on the GPU, in `packages/gpueffect` with buffers 128 to 159.

**On main:** only this page. `solve_effect_core.metal` and `solve_effect_loops.py` are empty there, and `layer`, `effect` and `transition` are unchanged.

**On the branch wip/effect:** everything else. It builds. The tests `effect`, `layer`, `transition` and `stagepaint` pass there without `--gpu`, and `farcalls.py` finds nothing. No other tests were run there. Three effects are wrong on the GPU (below), so do not merge it yet.

| File on the branch | What |
| --- | --- |
| `packages/gpueffect/gpueffect.vel` | The package: one function for each step, and the only place that copies pixels (`bring`, `touched`) |
| `packages/layer/layer.vel` | Calls in `blur`, `layPart` and `mattePart`, and the new `cells`, `weights`, `weightsIf` |
| `packages/effect/effect.vel` | A call at the top of each effect, and the new `edgesOf` and `onGpu` for the projection |
| `packages/transition/transition.vel` | A call in `picture` |
| `native/mac/shaders/solve_effect_core.metal` | Kernels by hand |
| `native/mac/shaders/solve_effect_loops.py` | Four loops taken from `effect`: invert, chroma key, luma key, HSL secondary |
| `native/mac/shaders/solve.py` | Two lines: a number that goes up by a constant (`i = i + 4`) follows from the index. The part "paint" plans the same change |
| `native/mac/shaders/solve_effect.metal` | Made by `solve.py` |
| `gputry.vel` | Runs everything on both processors and prints times and differences |

All other files on the branch that differ from main are older copies of other people's work, such as `grade`, `solve_look*` and `solve_paint*`. Do not take them.

### Compared with the CPU

`gputry` at 1920x1080. "Apart" is the largest difference of a channel after encoding, of 255. The limits are 1 for one channel and 0.02 for the mean.

| Works | Apart |
| --- | --- |
| Layers at rest, moved, scaled, turned, blurred, all blend modes, masks, mattes | 0.44 |
| Blurs, sigma 0.44 to 125, clear and held edges | 0.44 |
| Invert, chroma key, luma key, grade, table, HSL secondary | 0.01 |
| Noise, displace, normal grain | 0.11 |
| Mask, frame, directional blur | 0.03 |
| Drop shadow, choke, feather | 0.33 |
| Corner pin, light wrap, `transition.picture` | 0.20 |

| Wrong | Apart | Mean | What is known |
| --- | --- | --- | --- |
| Glow, both tries | 32 and 43 | 2.3 and 6.9 | The GPU is too dark. Not looked into. Compare the levels one by one: `bright`, then `thinColumn`/`thinRow` with their pads, `spread`, `shine` |
| Matte spread ("cleanup spread", 6 px) | 37 | 0.000015 | Only a few pixels. A guess: two donors with the same alpha, of which the CPU takes another one |
| Strong grain | 2.0 | 0.004 | One channel in some pixels. A guess: the CPU reads its response from a table of 1024 steps, and the kernel works it out |

### Times

One frame of 1920x1080 on an M4 Pro that was busy with other work, so they are rough. **The GPU times include copying the pictures there and back.**

| Step | CPU ms | GPU ms |
| --- | --- | --- |
| Blur | 26 to 74 | 2 to 6 |
| Grade | 39 | 2.0 |
| Table | 40 | 1.8 |
| HSL secondary | 66 | 2.2 |
| Grain | 44 | 2.8 |
| Directional blur, 120 px diagonal | 728 | 8.4 |
| Feather | 220 | 10.4 |
| Drop shadow | 34 | 3.6 |
| Light wrap | 366 | 6.5 |
| Light wrap, 60 px | 1126 | 11.3 |

Not measured: the GPU without the copies, Release Day before and after, and ten processes at once.

### Next steps

1. Repair the three wrong effects.
2. The painter of `stagepaint` (boxes, shadows, gradients, glows, strokes, triangles, text, pictures, `over`, `warp`) and the plates in `stage.lay` and `layObject`. Nothing of this is begun. Make groups and masks with `canvas.plate`.
3. Replace `bring` and `touched` in `gpueffect` by `gpucanvas` when it is there, and let `takes` ask `gpucanvas.there`.
4. Find from how many pixels on the GPU is faster. `SMALL` in `gpueffect` is 65536, which is a guess.
5. Turn `gputry` into `tests/gpueffect.vel` with a `.py`, in the way of `tests/gpusprite`.
6. Merge. The part "stamp" changes other functions of the same files: in `layer` the lens cards (`develop`, `reduce`, `pupils`, `openUp`, `sample*`, `photograph`, `exposeRows`), in `effect` the cloths (`surfaced` and below). Bring changes in one by one, never whole files.
7. Measure Release Day at 1920x1080 before and after.
8. Not looked at yet: the Lanczos functions `crop`, `inset` and `cutFrame` in `layer`.

### Good to know

- **Build** with Vela 0.8.0-dev and `MACOSX_DEPLOYMENT_TARGET=13.0`. Run `python3 solve.py` in `native/mac/shaders` after each change of a kernel or of a translated loop.
- **Compare** with `gputry x --gpu` for everything, or `gputry WORD --gpu` for the names with that word. It starts with `--gpu`. `host.hostNote(4, 4)` then sends the work to the CPU, and `host.hostNote(4, 0)` back to the GPU.
- **Do not call `layer.touched(p)` on the way to the GPU.** It reads all pixels on the CPU. The kernels work on the whole plate.
- **Buffers:** 128 canvas, 129 plate, 130 other picture, 131 copy to read from, 132 work of the blurs, 133 record or list of an effect, 134 tiles, 135 spread shadow, 136 and 137 light wrap.
- **Pictures in a buffer** keep the eight header words of the array, so width and height are words 0 and 1.
- **`gpucanvas` as announced:** `bring(c)` gives a buffer with the same words as the array, `touched(mut c)` follows a kernel that wrote, `there(c)` says whether the newest pixels are on the GPU, and `settle` is only for speed. `gpusolve.run` will no longer wait, so an error comes from the next call that waits. `gpusolve.fresh(slot, words)` gives an empty buffer for the list of one step.
- **The first call** of a kernel also builds it, so call each one once before measuring.
