# Wide scenes on the GPU

`packages/gpuwide` draws the scenes of `packages/worldwide` with Metal when a film runs with `--gpu`. The CPU stays the default and the reference. `docs/port/native.md` describes the tracer for plain scenes.

## How it works

1. `tracewide.exposeBy` prepares the plan, the tables of lights, probes and reservoirs, and the sample points. Probe and reservoir records are built on Metal and read back for reuse. Then it asks `gpuwide.expose` for the film.
2. `native/mac/gpu_wide.m` copies the arrays to the GPU with 32-bit words, builds Metal's ray tracing structures from the meshes and objects of the World, and runs the shader in tiles of up to 512 by 512 pixels.
3. The film comes back in the layout of `tracewide.spread`. With `--gpu`, the built-in denoiser runs the translated `trace.denoise` passes. Optional caustics and light shafts then use the same scene on Metal.

The shader `native/mac/shaders/wide.metal` is made by a program. `translate.py` reads the Vela source of `tracewide.pixel` and of every function that it calls, and writes the same code in Metal. So a feature of the CPU tracer cannot be missing on the GPU, and both follow the same random numbers. `wide_core.metal` holds what is written by hand: numbers and vectors, ray casts through Metal's structures, holes and balls, and the kernel.

### Motion during the shutter

The wide tracer selects vertex motion and instance motion independently. A deforming mesh with a fixed placement keeps its transform inline. Metal receives a separate transform buffer only if a visible instance has multiple transform keys. A drifting droplet uses the ray time inside its fixed bounding box. The ray queries, custom intersection functions and all auxiliary passes share the same motion flags.

`./velashot test gpuwide` switches between all four combinations while a camera follows the sum of the vertex and placement travel. It checks that a red edge stays sharp against the blue background and that a moving droplet stays centered. `python3 -B native/mac/shaders/farcalls.py --wide` compiles the different motion modes with and without intersection functions.

### Map uploads and volume bounds

Maps and volumes store double-precision samples. A NEON scan checks for nonfinite values, and volumes also reject negative voxels. Large scans split into independent ranges, except in forked workers. The wide tracer packs four ordinary words at once directly into shared Metal memory. It still handles raw integer indices and clamped exponents separately. For banks of at least 2 MiB the renderer checks the map content independently of geometry. Unchanged maps can stay in the shared scene buffer across rebuilds with the same layout.

In GPU mode grids of at least 262,144 voxels use [one SIMD group per 8 × 8 × 8 brick](../../native/mac/shaders/volume_bounds.metal). Each group includes the neighboring voxels that a trilinear sample can reach. The shader compares high and low words to preserve exact double maxima. Metal reads the existing scene pages until completion, without a second voxel array. Small volumes, CPU rendering and failed Metal mappings use the original CPU calculation.

`./velashot test gpuvolume materialvolume` compares the bounds word for word, checks partial bricks and odd offsets, and checks packed uploads against the scalar converter. To time a warm 128³ grid, run `.build/test/gpuvolume/run "$PWD" time` after the tests.

### Metal path pacing

Velashot tests alpha coverage during triangle intersection. A rejected hit continues traversal within that cast. The scheduler counts cutout objects and instances and divides a ray-segment budget by the bounce limit. At 1,024 cutouts this drops to 1 Mi segments on Apple GPU family 9 or later and 64 Ki on earlier devices. Measured GPU time still adjusts the sample count toward 160 ms per submission. Slow single-sample batches shrink subsequent tiles, and the cached scene retains the cap for matching sample and bounce counts.

Only the two path passes can retry a Metal timeout or interactivity preemption. The dispatcher waits for each command, clears the affected rectangle, halves its longer edge and restarts each child at sample zero with the original frame coordinates. This discards partial sums and preserves absolute sample order. The dispatcher stops after 64 retry splits or when both edges are at most 16 pixels. Auxiliary passes including atomic photon accumulation fail immediately. The native harness in `tests/gpuwide.py` exercises coverage, reset boundaries, timing and retry limits without triggering a driver watchdog.

### After a change in a traced package

`native/build.sh` runs the translator before each native build. By hand:

```
python3 native/mac/shaders/translate.py          # write wide.metal if a package changed
python3 native/mac/shaders/translate.py --check  # only compare
```

Commit `wide.metal` together with the package. `tests/gpuwide.py` fails if it does not match.

The translator knows the part of Vela that these packages use. When it meets something else, it names the function and the line on standard error and marks `wide.metal` as stale. The GPU then leaves wide scenes to the CPU and says why. These need a change in `translate.py`:

- A new 64-bit number in the path state, the plan or the light table (`WIDE_SLOTS`). Its upper half goes behind the words that the package counts, so that count has to be a constant like `tracepath.size`.
- A function that returns an array (`ROOM`).
- Another place that stores the surface point (`TOUCH`).
- Another shape of the loop over the samples in `tracewide.pixel` (`CUT`).

## Coverage

### Direct light, smoke and highlights

The default wide renderer weighs up to 16 lights at the shaded point when the light tree is inactive. A small scene can discard an away-facing spot or a panel hidden behind the surface and give more samples to a nearby dim lamp. The same probabilities apply when a reflected ray finds a light. Suns, stars and the environment keep their original share. Hair and transmitting surfaces accept light on both sides.

Metal skips objects with a zero ray mask when it builds acceleration structures. A triangle hit is checked against its plane using its two shorter edges. If a hardware shadow query reports a surface behind the ray, the shader restarts with a closest-hit query to avoid skipping a real occluder. `tests/gpuwide.vel` compares 2-unit and 200-unit tilted panels and narrow strips.

For smoke, `tracesmoke.bakeScene` and `tracesmoke.plumeScene` use the scene's lights. In uncoupled plumes a Metal ray pass bakes a visibility mask for each lighting cell. The CPU implements the same pass for films without `--gpu`. Both versions feed the same cone, order and random-walk calculations. See [Dense smoke](matter.md) for the sampling limits. `./velashot test gpusmokelight` checks the CPU and Metal paths, including the Metal submission count.

The ordinary RGB resolve and denoising stages scale over-range highlights by a single gain. A source at (130000, 260000, 65000) resolves to (32500, 65000, 16250). This keeps the original hue within the 65000 display buffer limit.

| Step | State |
| --- | --- |
| Textures, weathering, coat, films, fuzz, thin surfaces, all lights, domes, sky | done |
| Glass, dispersion, nested solids, instances, balls, the lens, motion blur | done |
| Hair, fur, cloth, skin and flesh | done |
| Fog, air, volumes, fire, smoke, mist, panes, stars | done |
| Probes and reservoirs | Each probe turn reads the last grid. Reservoirs keep the full 32-bit sample coordinates for each field. |
| Photons and shafts of light | Metal traces the photons, renders their normal and depth guides, filters the light, computes the half-resolution scattering and upsamples it. |
| Denoiser | Metal runs the built-in filter on an 18-word working image. Extra layers are unchanged. The optional Intel filter keeps its own path. |
| Picking and reveals | The CPU identifies the selected surface and its mirror. Metal samples the lamps, dome and indirect rays. The CPU combines contributions in ray order and runs `tracereveal`. |

`gpuwide.pass` selects an auxiliary kernel. The scene and its acceleration structures stay cached across passes. Each photon deposits a fixed-point value in two 32-bit atomic words. The previous low word determines the carry, so the sum is independent of thread order. The filter alternates between two buffers on the GPU. It runs the two chromatic passes only when dispersed photons landed.

The translator decides which path functions to inline independently of the auxiliary kernels. Including the additional call sites in that decision moved a few intersections in the fur study. `python3 -B native/mac/shaders/farcalls.py --wide` checks the resulting kernels with and without motion and alpha tests.

Nothing of a wide scene is refused today. `leave` in `packages/gpu` prints the reason when that changes.

Upstream's Metal files were read for reference. No code comes from them, because `tracewide` already ports the same formulas.

## Functions

| Function | Does |
| --- | --- |
| `gpuwide.expose(mut film, w, t, lut, o, digits, plate, words)` | The hook. False means that the CPU has to trace |
| `gpuwide.trace(...)` | The same without looking at `--gpu`. Returns a `Result` |
| `gpuwide.traceBy(..., tailored)` | `trace` with a choice of the shader |
| `gpu.settled(done)` | What a result means for the caller: a picture, the CPU, or an error that stops the film |

`trace` tailors the shader to pictures of at least 40 million paths (width × height × samples). Such a shader has no code for words that are zero in the whole scene. That is about a fifth faster and takes Metal up to two seconds to make, once for each set of features. The choice depends on the size alone, so a picture never depends on what was drawn before it.

## Differences

The 26 test programs of the renderer packages make 635 small films, up to 1024 samples per pixel. This is how far the GPU's are from the CPU's, as the mean difference over the mean brightness:

| Mean difference | Films as shipped | Films with rounded hashes |
| --- | --- | --- |
| below 0.001% | 576 | 579 |
| below 0.05% | 606 | 628 |
| more | 29 | 7 |
| more, and to one side | 1 | 1 |

- **Hashes of doubles.** Five places turn the bits of a double into a random number: holes in see-through maps (`worldcast.chance`), the walk under a skin (`traceskin`), shadow rays through volumes (`tracevolume.salt`), and smoke (`tracesmokemany.hash` and its seed in `tracefire`). The GPU has 32-bit numbers and draws others there. Such pictures have another noise with the same mean. The largest difference is 93%, in a test of skin that is almost black (mean 0.009, 1024 samples). The last column shows the same films from a private copy in which both renderers hash rounded numbers. It proves that nothing else is behind those differences.
- **Single precision.** A ray that passes an edge very closely may take the other side. That happens to about 4 of 100,000 paths through rough glass towards a narrow light, and it leans to neither side.
- **Texture coordinates of millions.** A test with coordinates of 5,000,000 and a lens of 0.000002 degrees is 5.3% darker, because single precision cannot tell its texels apart. This is the only known picture that is wrong and not only noisy.
- **Margin of rays.** A ray that leaves a surface starts at 2⁻²⁰ of the size of the numbers around it, so that it does not hit the same surface again. The CPU needs less.

## Times

M4 Pro, 1920 by 1080, 48 samples per pixel, the scenes of `tests/gpuwide.vel`. The CPU column is the time of all cores together, measured at 480 by 270 and multiplied by 16. Ten processes finish about ten times sooner. Both columns are path tracing only: tables, denoiser and overlays are CPU time in either case.

| Scene | GPU, seconds | CPU, seconds of one core |
| --- | --- | --- |
| Surfaces: textures, weathering, coat, fuzz | 4.6 | 411 |
| All kinds of light, dome and sky | 3.1 | 235 |
| Glass, instances, lens, motion blur | 5.4 | 394 |
| Hair, cloth and skin | 5.3 | 370 |
| Fog, air, volumes, fire and smoke | 5.2 | 567 |
| Probes, reservoirs and layers | 5.3 | 451 |
| A large room | 10.7 | 724 |
| Celadon, a plain scene | 0.44 | 208 |

The first wide picture after a change of the shader or of macOS takes about 2 seconds more, because Metal compiles the source for the selected passes. macOS keeps the result.

## Tests

`tests/gpuwide.vel` renders seven scenes on both, at 8 samples with the tailored shader and at 128 with the common one. The difference at 128 samples has to be below 6% and less than half of that at 8, and lean to no side. Guides and layers have to agree within 2%. `tests/gpuwide.py` checks that the shader matches the packages, that code which cannot be translated is named, that the native part builds without the packages, and that a machine without a GPU gets a reason. `run ROOT time` prints seconds per 1080p frame, and `run ROOT time cpu` does the same for the CPU.

## Language gaps

- Vela has no 32-bit words, so every array is copied and narrowed before a render.
- A module cannot be compiled for the GPU. The translator parses Vela by itself and has to follow the language.


`./velashot test gpuillumination` compares the same scene on the CPU and GPU. It checks all four reservoir fields, two probe turns, a spectral glass caustic with 32,769 photons, bilateral shafts at 41 × 33, four denoising passes and a pick. The test checks GPU submission counts at each step. The M4 Pro measured relative errors of 0.000004 for the caustic and 0.000120 for the shafts. The filter difference rounded to zero at six decimal places.
