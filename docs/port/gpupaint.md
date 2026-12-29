# 2D drawing, the shutter and the bytes of a frame on the GPU

The part "paint" of [gpu2d.md](gpu2d.md). The section below is for whoever goes on with the work. It goes away when the part is done.

## State

Last changed on 29 December 2026, when the work moved to another place.

**In short:** `gpucanvas`, the foundation for the other three parts, is written and tested on the branch `wip/paint`. It is not on `main` yet. Nothing of the shutter, the shapes, the text or the bytes of a frame uses it so far, so no film is faster yet.

### Done, on the branch wip/paint

The branch builds. These tests pass there: `gpucanvas` (new), `gpuwide`, `gpusprite`, `gpuliquid`, `gpuliquidcalm`, `gpusurface`, `gpuburst`, `gpufire`, `gpuflare`, `gpusteam`, `gpuriver`, `gpu`, `canvas`, `draw`, `font`, `layer`, `effect`, `stagepaint`, `film` and `filmfinish`. The whole suite has not run there.

| File | What |
| --- | --- |
| `native/mac/gpu_canvas.m` | New. Pages of a canvas, the handler for locked ones, twins, forks, lost pixels |
| `native/mac/gpu_queue.m` | New. Command buffers that nobody waits for, and buffers that go around |
| `native/mac/mac.h` | Their functions, `mac_wake` and `mac_wake_mut` |
| `native/mac/gpu_solve.m` | `run` checks all steps, then encodes them, and does not wait. `take`, `load` and `room` wait. `fresh` is new. Numbers from 256 on are twins of canvases |
| `native/host.c`, `native/pool.c`, `native/mac/video.m`, `gpu_oidn.m`, `gpu_sprite.m` | They wake a canvas before the system or several threads get it |
| `packages/gpucanvas` | New, the Vela side |
| `packages/canvas`, `packages/gpusolve`, `packages/host` | `canvas.plate`, `gpusolve.fresh`, the `extern` lines |
| `native/mac/shaders/solve.py` | One line, see "A failing test" |
| `native/mac/shaders/solve_paint_core.metal` | The kernels `gather`, `differ`, `undress` and `dress` |
| `tests/gpucanvas.vel`, `tests/gpucanvas.py` | New |

All `solve_*.metal` have another checksum in their first lines. Run `python3 native/mac/shaders/solve.py` after a merge instead of merging them. The branch has older versions of `packages/grade` and the look files than `main`: take those from `main`.

### Half done, on the branch wip/paint

- `gather` runs in the test only. `canvas.gather` does not call it yet.
- `differ`, `undress` and `dress` compile, but nothing has run them.
- `film` never calls `hostCanvasGuard`, so a frame is not drawn again after a failure of the GPU. The program ends with a message instead.

### A failing test

`gpuwide` fails on `main`. `solve.py` also builds libraries that name no package, and then it does so where there is no `packages` folder at all. In `main` of `solve.py`, before the loop over the libraries, this helps:

```python
if not os.path.isdir(root):
    return 0
```

Then run `solve.py` once, because its own text is part of every checksum. The branch has it, and `gpuwide` passes there.

### Design of gpucanvas

- **Problem:** films and about 30 packages read and write `c[i]` directly. Vela cannot tell anyone about it.
- **Answer:** while the GPU has the newest pixels, their pages are locked with `mprotect`. The first access raises SIGBUS, the handler copies the pixels back and unlocks, and the access happens again. So old pixels cannot be seen and new ones cannot be lost, without a call in any package. On an M4 Pro a lock of 50 MB takes 2 us and a stop 5 to 20 us, and then comes the copy.
- **Pages of their own:** the header has 8 words and must stay readable, because everybody reads `c[0]`. So word 8 has to be the start of a page. Vela gets arrays from `calloc` and ends them with `free`. `gpu_canvas.m` defines both, and the linker uses them for the program's own objects only. `hostPixels(n)` announces that the next array of n words is a canvas, and `calloc` then places it. `free` is how we learn that it ended.
- **States of a canvas:** black (no page exists, no copy needed), CPU, both (pages can be read, a write goes to CPU), GPU (locked).
- **Twin:** a buffer with the same words as the array, header included, as 32 bits. Loops of packages translate as they are.
- **Other arrays** work too, as guests: `bring` copies them there, and `touched` copies them back at once.
- **No waiting:** `run` only encodes. A command buffer goes off when the GPU has nothing to do or after 64 kernels.

The questions that a design like this has to answer:

| Case | Answer | Test |
| --- | --- | --- |
| System calls return an error instead of raising the signal | `host.c` and `pool.c` touch one pixel first | `system` |
| Forks | `pthread_atfork` brings all pixels home first. A child never uses a twin | `forks` |
| Two threads touch a locked page at once | Not safe, because the pages are open during the copy. Native code calls `mac_wake` before `dispatch_apply`. Vela code has one thread | None |
| An array ends or moves while it is locked | `free` gives the pages back to the system, and their lock goes with them. A move keeps the address | `ends` |
| A real crash | The handler gives other addresses back to the one before it, and the program ends | `wild` |
| Memory | 400 frames with three new canvases each stay at 150 MB. Above an eighth of the GPU's memory the oldest twins go home | `grow`, `many` |
| The GPU fails after `run` | The next `bring` or `take` says so. If only the GPU had a picture, the program ends with a message. With `hostCanvasGuard(1)` the caller gets to know it and can draw the frame again | `lost`, `again`, `older` |

### Next steps

1. Merge the branch, run the whole suite, and tell the parts look, effect and stamp that `gpucanvas` is there. They copy whole canvases until then.
2. `solve.py`: a number that goes up by a constant at the end of a pass (`i = i + 4`) should follow from the index like `n = n + 1`. In `head` the test `v[3][:2] != ('num', '1')` has to go. The part effect needs it.
3. The shutter in `film.develop`: `canvas.erase` and `canvas.gather` with the count of dropped channels. Then `film.polish`, and `host.same` in `film.produce`, which would bring every picture home. Then `hostCanvasGuard` around a frame, and drawing it again on the CPU.
4. The bytes of a frame: `native/frame.c` as a kernel, with its table of the curve, so that only the finished bytes come back.
5. Shapes and text. `draw.enclose` and `font.fill` give runs: a row, a first and a last pixel, a coverage. The plan is to collect them for each canvas and to paint them in one render pass, whose shader reads the pixel under it, so that the order stays. `bring` ends the list. `gpu_sprite.m` has such a shader.
6. How many processes a movie gets with `--gpu`. `film.crew` says 4 today. Measure.
7. Plates from `array()` in `layer.vel`, `stage.vel` and `film.blank` should come from `canvas.plate`.
8. `hostSprites` could paint straight onto a twin.

### Learned

- **Compiler:** use Vela at commit b79c94c. The newer one had a fault when it links.
- **Where it began,** 1920 x 1080 with 8 samples, 120 frames from second 1 to 3, on a Mac that did other work too: Write It Plain takes 15.8 s with one process and 3.8 s with ten, Release Day 42.9 s and 6.9 s. The goal is 100 frames a second for both.
- `canvas` must not import `gpu`, which pulls in the path tracer. So `gpucanvas` imports only `host`, and `hostPixels` looks for `--gpu` itself.
- Every program that makes a canvas now links Metal. A run of `tests/canvas` still takes 0.03 s.
- Words that kernels in flight still read must not change. So the header of a twin goes to the GPU with a copy command, in the order of the work.
- Names such as `open` cannot be used for our own things in native code.
