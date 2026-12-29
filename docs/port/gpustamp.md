# Stamps, cloths and lens cards on the GPU

Package `gpustamp`, with `native/mac/shaders/solve_stamp_core.metal` and
`solve_stamp_loops.py`. The plan for all four parts is in [gpu2d.md](gpu2d.md).

## State

The stamp work from `wip/stamp` is integrated here. The generated library still
needs to be compiled, tested and timed on an Apple Silicon Mac. Earlier M4 Pro
measurements on the original work branch are included below for comparison.

| Package | GPU path |
| --- | --- |
| `stampgfx` | Orb, comet, flare and shock wave |
| `stampcloud` | Shape, occupancy, reduced grids, peaks, lighting and views |
| `stamp` | Caustic bar and drop, surface, beam and hatch |
| `stampink` | Ink water, ink trail and window |
| `stampwave` | Frosted and bending waves |
| `stampstorm` | Rain and lightning |
| `stampglitch` | Block motion, crunch, tears, chroma, starvation, inversion and tube collapse, alone or combined |

The CPU stays the default. With `--gpu`, a film that can retry the frame shares
its canvas or plate through `gpucanvas`. An unguarded caller keeps its original
pixels until all commands for the stamp succeed. In that case only the rows
that can be read go to the GPU, and only the rows that can change come back.

The row functions use `given[0..3]` for the first column, column after the last
and channel count. The first pixel of a row is at `to`, including the eight
words of the canvas header. Per-stamp tables use fresh buffers so later stamps
cannot overwrite inputs still in use.

| Buffer | Use |
| --- | --- |
| 160 | Canvas for an unguarded call |
| 161 | Arguments of a row |
| 162, 166, 167 | Tables for one draw |
| 163 | Pixels before a wave or video effect |
| 164, 165 | Cloud bank and its mark |
| 168, 169, 170 | Video coordinates, tap grids and per-cell results |
| 171, 172, 173 | Staged pixels, uncertain pixel indices and corrections |

A bank is built once, then reused for views. Its mark samples the header and
about 4096 words, so treat banks as immutable. Call `gpustamp.forget()` before
reusing a bank that was changed in place.

## Matching the CPU

- At pixel (363, 223) of the 640 by 360 shock wave the double lane is
  119.999999986. A float rounds it to 120 and chooses a different spark.
  Near a boundary the GPU now checks the side of the ray using signed
  fixed-point coefficients with 40 fraction bits. The intercept uses the
  rounded coefficients too. A line through the centre stays there.
- A local C++ check of the translated shock loop against a double reference
  on black gave a maximum error of one code at widths 320, 640, 960 and 1920.
  This check does not exercise Metal or the canvas transfer.
- The bar, drop and brushed surface evaluate their noise corners per pixel.
  The hash uses one fused multiply-add to follow the CPU rounding. Ink water
  wraps integer texel indices after computing the fraction, avoiding the loss
  of detail from adding 1025 tile widths to a float.
- A wave copies its source and runs the row kernel in one command list.
  Frosted glass uses the same sRGB table as `gradegrain.encodeRow` and
  keeps alpha. A bending wave samples the original channels in linear light.
- Lightning builds the branch points and live flags once per row in double
  precision. Each thread measures the segments relative to the bolt origin
  and its own row. The flash uses the same encode and decode tables as the CPU.
- Rain keeps the original needle order in each 16 by 16 tile. One thread
  handles every needle at its pixel, avoiding races at crossings. Distances
  start at each needle’s corner. Both storm kernels use the exact integer
  stage coordinates for grain, computed on the CPU before conversion to float.
- A local C++ comparison of the translated storm lighting functions and their
  double equivalents found no differences above one code in 500,000 samples
  per function. This checks the lighting math in isolation. It does not cover
  geometry preparation or Metal dispatch.

### Video effects

The CPU chooses rows, motion vectors and taps in double precision. For
simple slips and tube collapse it sends only the axes. Moving blocks,
fractional boundaries and mixed effects use a source map over the visible
part of the tube. The two chroma taps share the source row. Their column
numbers fit into one 32-bit word up to a frame width of 65,536. Wider
frames with chroma use separate 32-bit columns.

At 1920 by 1080 the old map requested 63.28 MiB on each side for a full
frame. A portable test measured the following map sizes. These are buffer
requests. The GPU allocator can keep larger buffers for reuse.

| Mapped effect | Bytes per pixel | MiB per side | Reduction |
| --- | ---: | ---: | ---: |
| Motion, with or without chroma | 8 | 15.82 | 75% |
| Starvation without crunch | 16 | 31.64 | 50% |
| Crunch with any other settings | 24 | 47.46 | 25% |

The portable C++ model produced bit-identical output and the same number
of corrections before and after packing on all 84 cases. These included
four 1080p scenes and both sides of the 16-bit column limit. Full-width
draws with quantisation also skip one copy of the original rows. Partial
rows keep that copy to protect pixels outside the rectangle.

The GPU takes a coded copy of the frame with its coverage. For crunch,
`codecCells` measures brightness, edges, coverage and colour once per cell
in seven grids. Three grids cover the possible block sizes, three hold
their detail tiles and the last holds the strongest red in each colour
cell. The video kernel samples them, reduces the colour levels, applies
starvation, combines the effects and decodes the final mix.

Crunch and starvation can change a colour by many codes when a float
crosses a threshold. These modes wait for a list of uncertain pixels.
The CPU reruns just their taps and the same pixel loop in doubles, then
the GPU applies the corrections and publishes the staged rows together.
The original canvas is still intact if preparation fails. A deliberately
flat test at 0.15 luminance sent every pixel back for checking. A 384 by
216 test with full starvation checked 28 of 82,944 pixels on the gradient
sheet and 1,622 with random colours. Measure the map, the wait and any
readback as part of the effect.

A portable C++ check compared the translated kernels and map against the
previous CPU loop on 144 combinations of RGB and RGBA frames, full and
clipped rectangles, nine settings and four widths up to 640. The revised
CPU output matched bit for bit. The translated result differed by at most
one code, with mean error below 0.00007. This check bypasses the Metal
compiler, transfer of canvas pages and the command queue.

## Checks still needed on a Mac

Run `./velashot test gpustamp gpucodec stamp stampgfx stampcloud stampink stampwave stampstorm stampglitch`.
Read the output for skips. The Python check starts a separate run with
`--gpu`. It compares the CPU and GPU for canvases, plates, guarded frames
and unguarded wave and video paths. Each case must dispatch GPU work. After
encoding, each channel may differ by at most one code, with mean error
below 0.02. The stamp test also checks the cloud bank after repeated views.
The codec test runs each of ten settings with and without a guarded frame,
checks plate coverage and verifies that the threshold correction ran.

Run `python3 native/mac/shaders/farcalls.py`, followed by the full staged
checks in `HANDOFF.md`. Measure 1920 by 1080, a full cloud grid and small
rectangles before choosing size cutoffs for `gpustamp.worth`.

### Earlier measurements

The original work branch measured these times in milliseconds at 640 by
360, except clouds at 320 by 180. These predate the canvas and spark changes.

| Stamp | One core | GPU |
| --- | --- | --- |
| Clouds, grid and view | 277 to 634 | 4.2 to 5.9 |
| Flare | 19 to 33 | 0.4 |
| Comet | 5 to 6 | 0.2 to 0.6 |
| Orb | 3 to 6 | 0.5 to 0.7 |
| Shock wave | 8 to 12 | 0.3 to 0.4 |

## Remaining work

- Time video maps and threshold corrections on Apple Silicon. Check memory
  use when several large frames render at once.
- For lens cards and cloths see [gpueffect.md](gpueffect.md).

## What stays on the CPU

Stamps of your own, `stamp.pixels` and its relatives: a film gives a function for each pixel,
and that cannot be translated.
