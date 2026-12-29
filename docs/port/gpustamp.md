# Stamps, cloths and lens cards on the GPU

Package `gpustamp`, with `native/mac/shaders/solve_stamp_core.metal` and
`solve_stamp_loops.py`. The plan for all four parts is in [gpu2d.md](gpu2d.md).

## State

This part is not finished. This section is for whoever goes on with it.

**The main tree has nothing of this part** but this file and two empty lists. The work is on
the branch `wip/stamp`: `tree/` is a copy of the repository with the changes, and `base/` is
the same copy with the old packages, to compare with. `tree/` builds. `farcalls.py` finds
nothing there and `translate.py --check` ends with 0. The tests in `tests/` have not run.

### Done

These draw on the GPU. Times are milliseconds at 640x360, the best of three runs on an
M4 Pro that other work kept busy. The difference to the old CPU picture is in steps of 255.

| Stamp | One core | GPU | Worst | Mean |
|---|---|---|---|---|
| Clouds, grid and view, four scenes | 277 to 634 at 320x180 | 4.2 to 5.9 | 0.22 | 0.0004 |
| Flare, two scenes | 19 to 33 | 0.4 | 0.004 | 0 |
| Comet, two scenes | 5 to 6 | 0.2 to 0.6 | 0.004 | 0 |
| Orb, two scenes | 3 to 6 | 0.5 to 0.7 | 0.33 | 0.0005 |
| Shock wave, two scenes | 8 to 12 | 0.3 to 0.4 | **39** | 0.0014 |

- The shock wave is not right yet. In scene 20, 58 values are off by more than 1. Nobody has
  looked for the reason. The first guess is the number of a spark's lane, `u64(lane)`, where
  the angle falls on the border between two lanes. Look at pixel 363, 223.
- Not measured: 1920x1080 on the GPU, and the grid of clouds at full size. So no goal of
  gpu2d.md is proven.
- The CPU loops of `stamp`, `stampcloud`, `stampgfx`, `stampink` and `stampwave` are now
  functions for one row. All 60 scenes at 320x180 on one core give the same bytes as before.
  Several workers have not been compared.

### Half done

- Split into rows, with no kernel yet: bar, drop, card, beam, hatch, ink water, ink trail,
  window, frosted wave, bending wave. `gpustamp.worth` names the kernels that exist, so the
  CPU draws all others. `gpustamp.frosted` and `gpustamp.bend` only return false.
- Not begun: codec and its tube, lightning, rain, cloths, lens cards, `tests/gpustamp.vel`,
  and the number of pixels from which the GPU is faster.

### Files of the branch

| File | What it is |
|---|---|
| `tree/packages/gpustamp` | new: buffers 160 to 167, `bring` and `touched` for a canvas, `draw` to `draw3` for rows, the bank of clouds |
| `tree/packages/stamp`, `stampcloud`, `stampgfx`, `stampink`, `stampwave` | split into rows, with the calls |
| `tree/native/mac/shaders/solve_stamp_core.metal`, `solve_stamp_loops.py` | by hand. `solve.py` makes `solve_stamp.metal` from them |
| `b.sh TREE NAME` | builds `TREE/NAME.vel` into `TREE/.build/NAME`. `VELA` names the compiler |
| `scenes.part`, `golden.main`, `ref.tail` | 60 scenes, and the pieces of the programs below |
| `golden.vel`, in both copies | `golden FIRST LAST JOBS WIDTH` prints scene, hash and tenths of a millisecond |
| `base320.txt`, `base1920.txt`, `tree320.txt` | what it printed on one core |
| `base/ref.vel` | `ref WIDTH SCENE...`, started in `base/`, writes pictures into `ref/` |
| `tree/cmp.vel` | `cmp WIDTH TIMES --gpu SCENE...`, started in `tree/`, draws and compares with `ref/`. With `cpu` for `--gpu` it checks the CPU loops |
| `split.py`, `gfxsplit.py`, `stampsplit.py`, `inksplit.py`, `cloudsplit.py` | how the packages were split. They have run: do not run them on `tree/` again |

`ref/` has 900 MB. Leave it out and make it again with `base/ref.vel`, which was not built
again since its path became relative.

Scenes: 0-3 clouds, 4-6 frosted wave, 7-9 ink water, 10-13 codec (12 is the tube), 14-15
flare, 16-17 lightning, 18-19 bending wave, 20-21 shock wave, 22-23 beam, 24-27 cards, 28-30
drops, 31-32 comet, 33-34 orb, 35-36 rain, 37-38 ink trail, 39-40 bar, 41 hatch, 42 window,
43-52 cloths, 53-59 lens cards.

### Next steps

1. Find the fault in the shock wave.
2. Kernels for the rows that are split. A `Loop` with `layer='y to'` and the name in `worth`
   is all for most. Lists of `stamp.memo` need `own=`. `stamp.hash` and `stamp.noise` need
   versions by hand. The frosted and the bending wave need a copy of the frame on the GPU.
3. Codec, lightning, rain, as described below.
4. Lens cards. They are in `packages/layer`, not in `packages/effect`: `develop`, `reduce`,
   `pupils`, `openUp`, `sampleLevel`, `sampleBetween`, `sampleArea`, `photograph`,
   `exposeRows`. Then the cloths in `packages/effect`: `surfaced`, `drawFace`, `drawSheet`,
   `drawQuads` and the fabric functions. The part "effects" changes the rest of both files.
5. Compare at 1920x1080, measure, and set the borders in `worth`.
6. `tests/gpustamp.vel` and `.py`, like those of `gpusprite`. They also compare the words of
   a bank that `gpustamp` repeats. Run the tests of all packages that changed.
7. Merge into the main tree, and switch `bring` and `touched` to `gpucanvas` once it is
   there. Its buffers have the header of the canvas, as the kernels here expect.
8. The rest of this document, and then take this section away.

### Learned

- `given` holds the first column, the column behind the last, the words of a pixel and then
  the row's own numbers. `to` is the word of the row's first pixel, header included.
- From reading `Solve.make`: `solve.py` drops an `if` around the loop and a `return` in front
  of it, without a word. Such a condition has to be inside the loop.
- Names that keep something from pixel to pixel cannot be translated. For the codec, let one
  thread draw a span of pixels with the whole function.
- `stamp.ign` decides where a print has a dot, and floats lose the digits that matter. The
  core file counts in parts of 2^64 instead.
- `stamp.narrow` rounds to a float, so by hand it does nothing. In `stamp.hash` the sum needs
  one `fma`.
- The ink trail has `sin(h) * 43758`, which floats cannot follow. `stampink.blots` now makes
  a table of all cells, for both processors.
- Lightning: the points near each row can come from the CPU as a table, in doubles.
- Rain: needles cross, so threads for needles would race. Give each row a list of its
  needles, and let every pixel look through it.
- A bank stays on the GPU between views. `gpustamp.trace` sums up some 4096 of its words to
  see whether it is the same one.
- The programs were built with an older Vela, because the one of that day had a fault with
  small programs.

## What stays on the CPU

Stamps of your own, `stamp.pixels` and its relatives: a film gives a function for each pixel,
and that cannot be translated.
