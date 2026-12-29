# Layers and effects on the GPU

## State

The layer, effect and transition work from `wip/effect` is integrated here for Apple Silicon testing. The CPU remains the default. With `--gpu`, a frame that `film` can draw again shares canvases and plates through `gpucanvas`. Other callers and two-channel mattes use separate buffers so the caller still has the original pixels if the GPU fails.

| Part | Work on the GPU |
| --- | --- |
| `layer` | Compositing, blend modes, mattes and masks, Gaussian blur with held or clear edges, Lanczos crops and insets, lens card development, pupil filtering and projection |
| `effect` | Invert, chroma and luma keys, grading, LUTs, HSL secondary, noise, displacement, grain, masks, frames, directional blur, glow, matte cleanup, drop shadow, corner pin, light wrap, surface grids, folded sheets and cloth |
| `transition` | `picture` with 4 × 4 samples per pixel |

`layer.make` now calls `canvas.plate`. The layers in a frame can stay on the GPU between operations. The threshold is still an estimate of 65,536 pixels unless the GPU already has the pixels. The solver gets a fresh buffer for the table or tap list of each operation.

## Changes since the first comparison

- **Glow.** The coarsest level never reached the output. The upward pass now spreads level i + 1 into level i, down to level 1, just as `effect.spreadLight` does. The weight for each level is stored in the previous record.
- **Matte spread.** When two donors have nearly equal coverage, converting to float can change which color reaches a transparent pixel. The spread passes the original alpha words for ordering. Strict comparison keeps the earlier tap for an exact tie. Reading the alpha may bring a GPU plate back to the CPU. A plate already painted in floats has only that precision.
- **Strong grain.** Computing a rotated position in floats can change the 10-bit weights of the noise lattice. The CPU now supplies the two axes separately, with 40 fractional bits. The GPU adds them per pixel and interpolates the same 1,026 response entries as `effect.developRow`. Very close to half a weight step, the rounding can still differ from the CPU's successive additions.
- **Crops and insets.** `layer.cutFrame` still checks the crop and computes both Lanczos tables on the CPU. The GPU filters the source rows that contribute, then the columns. A crop repeats the edge texels. An inset samples transparent black outside the picture and applies the matte after filtering. Coordinates that exceed signed 32-bit range stay on the CPU.
- **[Lens cards](gpulens.md).** `gpulens` handles textures, light passes, development and projection. For pictures of at least 65,536 pixels, `layer.pupils` passes the two original weight tables to the GPU. Each of the six blur levels reads a sharp level of the developed picture. These reusable pyramids have 16 header words and use separate buffers.
- **[Cloth and folded sheets](gpucloth.md).** The CPU resolves edges and depth in face order. In `effect.drawQuads`, a later face wins when two depths differ by at most 0.00000003. The GPU uses those face numbers to shade blocks of 2 × 2 pixels, including blocks split across several faces.

## Tests

Run `./velashot test gpueffect layer effect transition stagepaint` on an Apple Silicon Mac. Read `.build/test/gpueffect/check.txt` and `out.txt` for skips. The Python check starts the test again with `--gpu`. Each case renders its reference on the CPU, checks for actual GPU work, and compares encoded channels. A difference above 1 in 255 or a mean of 0.02 or more fails the test. The tests include a pair of different donor alphas that round to the same float and a plate offset far from the origin.

The crop tests cover native resolution, fractional positions, held edges, a grey inset, an offset inset on black and a 16 to 1 reduction. They use both canvas and plate destinations. The pupil test checks every value in all six levels, then compares images projected from both results on the CPU.

Run `./velashot test gpucloth gpulens` for the surface and lens checks. The Linux checks regenerated the effect shader in memory and compared numerical models of the corrections and Lanczos passes. They cannot establish Metal compilation, pixel parity on the Mac or performance. The [Mac run](gpu2d.md#mac-validation) passed `gpueffect`, `gpucloth`, `gpulens` and `farcalls.py`. The full staged check still requires ray tracing.

## Buffers

128–130 hold pictures on the copy path, 131–132 are scratch space, 133 holds tables or lists, 134 holds tile ranges, 135 holds spread shadow, 136–137 hold light wrap, 138 holds the grain axes and 139 holds the original alpha words for matte spread. The range 140–149 is reserved for surfaces and 150–159 for lens cards. The buffers of shared canvases are assigned by `gpucanvas`.

## Earlier timings on wip/effect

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

## Still to check

- Measure the threshold for each effect, and Release Day at 1920 × 1080 with one and ten processes.
- Check the cost of the Lanczos tables for frequently repeated crops.
