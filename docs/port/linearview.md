# linearview

What the linear engine does with a finished frame: the glow, the bytes of the preview, the scopes and the display proof. The engine itself is `projecthostlinear`. Run `VELASHOT_TEST_JOBS=2 ./velashot test projecthostoptical projectlineardisplay projectlinearscopes projectlinearproof gradelens`. No test takes more than 2 seconds. Each compares 1, 4 and 10 workers bit by bit.

All functions take a plate `c`: 8 words (width, height, both as f64 bits, 4, zeros), then associated linear Rec. 709 RGBA as f64 bits, rows from the top. Its values are ones that a HALF can hold.

## Metal compositing and preview

`--engine linear --gpu` composites up to eight visible layers in a single Metal dispatch for preview, stills and movies. The supported modes are normal, add, multiply and matte. `native/mac/gpu_linear_stack.m` stages the decoded plates in a shared HALF buffer. `gpu_linear_stack.metal` tracks residuals when adding signed light and rounds to HALF at the end. Failed dispatches leave the destination clear for a CPU retry. The CPU still handles glow, scopes, 16-bit proof conversion and EXR encoding.

`./velashot project preview PROJECT --engine linear --gpu` uses Metal to scale a crop in linear light, remove premultiplication for transparent previews, apply the Rec. 709 curve and pack BGRA bytes. This covers the display step of PNG, JPEG and raw previews. It leaves the original plate alone.

`native/mac/gpu_linear.m` passes the cropped pixels and interpolation weights to `native/mac/shaders/gpu_linear.metal`. The output is copied only after a successful dispatch. Nonfinite samples, severe cancellation of signed light or a missing device leave that conversion to the CPU, with a diagnostic on stderr. Without `--gpu` the original CPU implementation runs throughout.

`projectlineardisplay` checks seven Metal windows against CPU output to within one code value and exercises a cancellation that requires double precision. `projectrenderlinear` checks the four-layer shadow and light stack against CPU pixels and a transparent preview with Metal enabled and disabled. On an M4 Pro, scaling a 1920 × 1080 transparent plate to 1280 × 720 took 12.4 ms on four CPU workers and 5.7 ms on Metal, median of five warm conversions including transfers. The first Metal call took 78 ms.

## Coverage

| Upstream file | State | Notes |
| --- | --- | --- |
| linux/linear_optical.c, mac/linear_optical_mac.m, mac/shaders/linear_optical.metal.inc | done | In `projecthostoptical`, on the levels of `gradelens` |
| linux/linear_seq.c, `bs_linux_linear_to_bgra8` | done | In `projectlineardisplay`. The rest of the file is the plate cache of the engine |
| mac/shaders/linear_stack_bgra.metal.inc | done | In `projectlineardisplay` |
| project/render/linear_scopes.blood | done | In `projectlinearscopes`. The EXR header (`proj_ls_header`) belongs to the EXR writer |
| project/render/linear_proof.blood | done | In `projectlinearproof` |
| host/tests/linear_interop_tests.blood | done | The bad windows of a preview in `projectlineardisplay`, the stack in `projecthostlinear`, the cache in `projectrenderlinear`, the rest in `projectlinearinterop`. The cases about handles that are open for an export have nothing to test |
| host/tests/gpu_optics_tests.blood | done | Its linear cases test the veil of CinemaGrade and not this glow: `gradebloom`, `gradefilm` and `gradelook`. The holdout and the dome are in the tests of the tracer, the steps of a graded ramp in a movie in `casesoptics` |

Upstream has no test with numbers for this glow, the scopes or the proof. The Python files beside our tests compute every value again from the formulas.

## Functions

| Function | What it does |
| --- | --- |
| `projecthostoptical.Glow(strength, radius, threshold, knee, red, green, blue)`, `valid(g)`, `off(g)` | the settings, whether they are allowed, and whether they do nothing |
| `projecthostoptical.spread(g, mut c)`, `spreadBy(jobs, g, mut c)` | the glow, rounded to HALF |
| `projecthostoptical.half(x)` | the nearest number that a HALF can hold, at most 65504 from zero |
| `projectlineardisplay.bgra(jobs, c, clear, x, y, w, h, toW, toH, mut raw)` | a window at any size as packed BGRA of 8 bits; `Result<bool>` |
| `projectlineardisplay.code(x)`, `table()`, `coded(x, table)` | one number on that curve, plainly and fast |
| `projectlinearscopes.analyze(mut d, c, options)`, `analyzeBy(jobs, mut d, c, options, clear)` | the signed scopes as a node in `d`; `Result<u64>` |
| `projectlinearscopes.fits(width, height)` | the size limit, to check before drawing |
| `projectlinearproof.analyze(mut d, c, options, clear)`, `analyzeBy(jobs, …)` | `{"scopes": …, "display": …}` |
| `projectlinearproof.save(jobs, mut d, c, options, clear, path)` | the same, and writes the 16-bit PNG |
| `projectlinearproof.ready(d, options, path)` | refuses a region or a file that exists, to check before drawing |
| `projectlinearproof.code(x)` | linear light as a code of 16 bits |

`options` is a map with `roi` and `histogram`, or `projectdoc.NONE`.

## Differences

- The glow and the preview use double precision, and upstream uses single. The formulas were evaluated in single precision in C for comparison. Of 2.8 million glow values, 448 and 324 differ in two cases, each by one HALF step. All 15361 HALFs from 0 to 1 give the same preview byte. Of 2.0 million colors divided by their alpha, 17 differ, and of 4.0 million scaled ones 29, each by one code.
- The scopes read the plate and not an EXR file, so the errors about a damaged file do not exist.
- With several faults in one picture, the proof names those of the scopes first. Upstream names the first one from the top.
- The PNG takes the Rec. 709 profile of macOS, as upstream does there. Without it, it takes the one of `projectrenderproof`, whose label says Velashot.
- An error leaves no half-written PNG. Upstream can leave one.

## Times

Milliseconds for 1920x1080, best of four, with 1 / 4 / 10 workers. The machine had other work, so they are high.

| Work | ms |
| --- | --- |
| Glow | 155 / 101 / 88 |
| Preview at the same size | 65 / 27 / 27 |
| Preview at 1280x720 | 24 / 13 / 14 |
| Preview with alpha, scaled | 113 / 44 / 33 |
| Scopes | 67 / 24 / 18 |
| Scopes with a histogram | 89 / 35 / 31 |
| Proof | 159 / 55 / 40 |
| Proof with alpha | 457 / 128 / 78 |
| Proof with alpha and its PNG | 485 / 163 / 111 |

## Requests

None.

## Language gaps

- A buffer of bytes cannot be shared between workers, only one of words. The preview packs two pixels into a word and unpacks them afterwards, which costs part of the gain.
