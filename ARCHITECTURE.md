# Velashot architecture

Velashot is a Vela port of the core of [Bloodshot](https://github.com/anomalyco/bloodshot), a code-first film studio. A film is a pure function from a time in nanoseconds to a frame. Films render on the CPU by default. With `--gpu`, 2D drawing, effects, film looks, simulations and path tracing can use Metal.

## Vela rules that shape the code

- Records hold at most eight numbers, strings or Blobs. They cannot nest or hold buffers, so bulk data lives in flat `u64[]` arenas. Store doubles with `floatBits(x)` and read them with `fromBits(n)`.
- Name fixed numbers and text with `const` at the top of a file, and use `enum` with `match` for choices. There are no globals. Older packages use functions without parameters, such as `fn rate() -> u64`, and keep them.
- Parameters are read-only, including numbers. Copy one to a local to change it.
- A growable `vector` cannot be returned or put in a field. Build in a `vector`, copy to `array(n)`, then `return move data`.
- A package is `packages/NAME/NAME.vel`. Import it by name and call `NAME.fn`. Import every package you use directly.
- `packages/host` declares the `extern` functions. The two exceptions ask Core Text: `packages/font` for letters the project has no font for, and `packages/projecttextfont` for the installed fonts.

## Shared layouts

**Canvas** `u64[]`. The 8 header words hold the pixel width and height (0–1), stage width and height in points as bits (2–3), zeros (4–6) and the mark of the stage look or zero (7). Pixels start at word 8, three linear-light Rec.709 doubles (r, g, b) each, row by row from the top left. Values can exceed 1. Pixels per point is `width / stage width`.

**Mesh** `u64[]`. Header of 8 words: 0 vertex count `n`, 1 triangle count `m`, 2 UV offset, 3 colour offset, 4 tangent offset, 5 joint offset, 6 weight offset, 7 bone count. `skin` sets the last three; they are zero in a mesh without a skeleton. Then `3n` position doubles, `3n` unit normal doubles and `3m` vertex indices. Optional sections follow in any order: `2n` UV doubles, `3n` linear colour doubles and `4n` tangent doubles (xyz and a sign). An offset is an absolute word index, and zero means the mesh has no such section. Every reader must accept a mesh without them.

**Plate** `u64[]`. A layer with transparency. The header is the same as a canvas, except that word 4 is 4. Pixels are premultiplied linear-light doubles (r, g, b, a) from word 8. A canvas has 0 in word 4. Words 5 and 6 of a plate give its place, in pixels, in the frame it is a window of.

**Canvases and plates on the GPU.** Use `canvas.make` or `canvas.plate` so that `gpucanvas` can keep the pixels on the GPU between draws. Its buffer has the same layout in 32-bit words. Doubles become floats and the look mark stays on the CPU. The first CPU access brings the pixels back. In a guarded frame, `film` waits for the GPU before releasing the result. If the frame is lost, the worker draws it again on the CPU.

**Path** `u64[]`. Header of 8 words: 0 command count, 1 point count, 2 fill rule (0 nonzero, 1 even-odd), 3–7 zero. Then one word per command (0 move, 1 line, 2 quadratic, 3 cubic, 4 close), followed by x and y doubles for each point in order: one point for a move or line, two for a quadratic, three for a cubic, none for a close.

**Texture** `u64[]`. Header of 8 words: 0 width, 1 height, 2 channels (1 to 4), 3 colour space (0 linear, 1 sRGB), 4 wrap (0 repeat, 1 clamp, 2 mirror), 5 mip levels after the first, 6–7 zero. Then row-major doubles from the top left. Mip levels follow the image from large to small. A texture with more than four channels is a sheet that packs several maps.

**Material** `u64[]` of `material.size` words. `packages/material` names every word. The first 12 are the order that a World material has always had. A renderer reads the copy from `material.prepared(m)`.

**Map bank** `u64[]`. All the textures of a scene in one buffer. Fill a `vector` with `material.addMap`, then read the result of `material.sealed`. Map number 0 means no map.

**Grid** `u64[]`. A dense 3D field. Header of 16 words: 0–2 cell counts x, y, z, 3 channels, 4 cell size, 5–7 minimum corner, 8–15 zero. Then doubles with x varying fastest, then y, then z.

**Cloud** `u64[]`. Particles or bodies. Header of 8 words: 0 count, 1 words per item, 2–7 zero. Every item starts with position xyz, radius and an id. The owner documents the words after those five.

**World** `u64[]`. Header of 64 words: 0 triangle base, 1 triangle count, 2 node base, 3 node count, 4 material base, 5 material count, 6 light base, 7 light count, 8 ray blocks that `world` builds for its own walk, 9 triangle attribute base (0 when no mesh has UVs, colours or tangents), 10 words per material (0 means 16), 11 map bank base (0 for none), 12 map bank length, 13–31 reserved for `world`, 32–63 free for the film. A reader must take the material size from word 10, and refuse a scene whose features it cannot draw. All bases are absolute word offsets.

- Triangle, 20 words: positions p0 p1 p2 (9), normals n0 n1 n2 (9), material index, zero. World space, reordered by the BVH.
- Node, 8 words: minimum xyz, maximum xyz, first, count. A leaf has count > 0 and `first` is a triangle index. An inner node has count 0 and `first` is the index of its left child. The right child is `first + 1`. The root is node 0.
- Material, 16 words: albedo rgb, metallic, roughness, base ior, clearcoat, coat roughness, coat ior, emission rgb, 4 zero.
- Light (rectangle that emits from both faces, hidden only from camera rays), 16 words: center xyz, half-axis u xyz, half-axis v xyz, unit normal xyz, radiance rgb, area.

**Camera** `u64[]` of 16 words: eye xyz, unit right xyz, unit up xyz, unit forward xyz, focus distance, tangent of half the vertical field of view, lens radius, zero.

**Track** `u64[]`. Header of 8 words: 0 frame count, 1 sample rate, 2–7 zero. Then interleaved stereo doubles.

## Packages and signatures

| Package | Public functions |
| --- | --- |
| `num` | Math, `hash`, `hash2`, `unit` (done) |
| `vec` | `V3` and its operations, `load`, `store`, `append` (done) |
| `host` | Binary files, directories, `fork`, `wait`, `exit`, `run` (done) |
| `clock` | `ms(n) -> u64`, `secs(ns) -> f64`, `beatNs(bpm: f64, beat: u64) -> u64`, `beatS(bpm, beat) -> f64`, `ramp(t, start, dur) -> f64`, `flash(t, at, decay) -> f64`, `bezier(x1, y1, x2, y2, u) -> f64`, `frameNs(frame, fps) -> u64`, `frameCount(durationNs, fps) -> u64`, plus the common upstream eases |
| `color` | `struct Rgb { r g b }` linear, `srgb(r: u64, g: u64, b: u64) -> Rgb`, `encode(linear) -> f64`, `decode(coded) -> f64`, `mix(a, b, u) -> Rgb` with upstream's `mix_color` semantics |
| `canvas` | `make(width, height, stageW: f64, stageH: f64) -> u64[]`, `plate(width, height, stageW: f64, stageH: f64) -> u64[]`, `fill(mut c, Rgb)`, `accumulate(mut sum, c, weight)`, `erase(mut c)`, `toRgb8(c) -> u8[]` (sRGB, rounded, no dither) |
| `draw` | `panel(mut c, x, y, w, h, radius, Rgb, alpha)`, `disc(mut c, x, y, r, Rgb, alpha)` in points with analytic antialiasing, linear-light compositing |
| `lettering` | `bake(mut store: vector, font, designPt, tracking) -> u64` prepares the ASCII letters of a face once. `write(mut c, book, face, s, Pen, ink)` then draws a line, part of a line or a clipped line with the pixels `font.write` gives. `width(book, face, s, size, count) -> f64` |
| `font` | `system() -> u8[]`, `open(path) -> u8[]`, `advance(font: u8[], s, sizePt) -> f64`, `write(mut c, font: u8[], s, x, y, sizePt, Rgb, alpha)` where x, y is the top left of the line box as in upstream's `draw_text` |
| `mesh` | `lathe(profile: u64[], segments) -> u64[]` (radius, height pairs), `ring(inner, outer, height, bevel, segments)`, `cyclorama(width, front, back, radius, height)`, `panel()` |
| `world` | `place(mut tris: vector, mesh: u64[], offset: V3, material: u64)`, `material(mut mats: vector, albedo: V3, metallic, roughness, ior, clearcoat, coatRoughness, coatIor)`, `areaLight(mut lights: vector, center: V3, target: V3, up: V3, width, height, radiance: V3)` (upstream's `area_light` takes flux, so divide by π × width × height first), `build(tris: vector, mats: vector, lights: vector) -> u64[]`, `struct Hit { t u v triangle found }`, `nearest(w: u64[], o: V3, d: V3, limit: f64) -> Hit`, `blocked(w, o, d, limit) -> bool` |
| `camera` | `photograph(eye: V3, target: V3, focus, sensorHeight, focal, stop) -> u64[]`, `project(cam: u64[], aspect, p: V3) -> V3` (x, y in 0..1 from top left, z depth) |
| `trace` | `struct Options { spp bounces seed exposure denoise envR envG envB }`, `render(mut c: u64[], w: u64[], open: u64[], close: u64[], o: Options, jobs: u64)` |
| `grade` | `cinema(mut c, logContrast, bloomThreshold, bloomIntensity, bloomRadiusPx, vignette)`, `appleDark(mut c)` |
| `sfx` | `track(durationNs, rate) -> u64[]`, `harmonicTick(mut t, hitS, freq, pan, db)`, `anticipationRiser(mut t, hitS, leadS, db)`, `masterClean(mut t, lufs, ceilingDbtp)` |
| `loudness` | BS.1770 `integrated(t) -> f64`, `truePeak(t) -> f64` |
| `wav` | `encode16(t: u64[]) -> u8[]` |
| `png` | `encode(rgb: u8[], width, height) -> u8[]` with real DEFLATE compression |
| `film` | Command line, parameters, stills, movies, lint. See its source for the callback types |
| `random` | Blood's `std.rand`: `word(seed, k)`, and a stream from `seeded(seed)` with `next`, `below`, `unit`, `between`, `normal`, `shuffle` |

Later packages document their functions in `docs/port/`:

| Report | Packages |
| --- | --- |
| [motion](docs/port/motion.md) | `clock`, `motion*`, `seq*` |
| [fields](docs/port/fields.md) | `color`, `linalg`, `noise`, `space`, `decimal` |
| [surface](docs/port/surface.md) | `sdf`, `texture*`, `material*` |
| [mesh](docs/port/mesh.md) | `mesh`, `meshops`, `spline`, `meshio`, `patch` |
| [audio](docs/port/audio.md) | `sfx`, `loudness`, `wav`, `mix`, `music`, `audio*` |
| [stage](docs/port/stage.md) | `stage*`, `kit*`, `comp`, `track2d` |
| [vector2d](docs/port/vector2d.md) | `draw`, `shape`, `svg`, `layer`, `effect`, `transition` |
| [look](docs/port/look.md) | `grade*`, `stamp*` |
| [text](docs/port/text.md) | `font`, `lettering`, `typeset`, `reveal`, `caption` |
| [bodies](docs/port/bodies.md) | `rigid*`, `deform*`, `fracture*` |
| [tracer](docs/port/tracer.md) | `trace*`, `bsdf*`, `light*`, `world*`, `scene*`, `camera*` |
| [matter](docs/port/matter.md) | `particle*`, `pyro*`, `sand*`, `mpm*`, `organic*` |
| [fluids](docs/port/fluids.md) | `fluid*`, `liquid*`, `river*`, `wave*` |
| [character](docs/port/character.md) | `rig*`, `solve*`, `locomotion*`, `skin*` |
| [cloth](docs/port/cloth.md) | `xpbd*`, `avbd*`. A simulated world is one `vector` |
| [edit](docs/port/edit.md) | `edit*`, `projectdoc*`, `projectops*`, `projectpack*` |
| [media](docs/port/media.md) | `projectmedia*`, `plate*` |
| [project](docs/port/project.md), [linearview](docs/port/linearview.md) | `projectrender*`, `projecthost*`, `projectcli*`, `projectclipreview`, `projectlinear*` |
| [finish](docs/port/finish.md) | `projecttext*`, `projecttrack*`, `cleanup*` |
| [verify](docs/port/verify.md) | `verify*`, `measure*`, `qa*` |
| [commands](docs/port/commands.md) | `commands*`, `worker*`, and the programs in `tools/`. `workercontrol` and `workersteer` steer an open viewer |
| [farm](docs/port/farm.md) | `farm*`: the frames of a film on several Macs |
| [oidn](docs/port/oidn.md) | `oidn`: Intel's denoiser, loaded when a film starts |
| [gpu2d](docs/port/gpu2d.md), [gpupaint](docs/port/gpupaint.md) | `gpucanvas` shares pixels and paints runs of shapes and text, `gpustage` paints gradients, glows and windows, `gpupaint` adds shutter samples and checks for repeated frames, `gpuframe` packs pixels for the movie encoder |
| [gpueffect](docs/port/gpueffect.md), [gpucloth](docs/port/gpucloth.md), [gpulens](docs/port/gpulens.md) | `gpueffect` handles layers, masks, effects, transitions and shading of folded sheets and cloth. `gpulens` develops and projects lens cards |
| [gpulook](docs/port/gpulook.md), [gpustamp](docs/port/gpustamp.md) | `gpulook` runs the film looks, `gpustamp` paints built-in stamps and video effects |
| [gpumpm](docs/port/gpumpm.md), [gputext](docs/port/gputext.md) | `gpumpm` and `gpusand` advance granular materials and slopes. `gputext` maps glyphs and computes advances and pair positioning for long runs. |
| [performance](docs/port/performance.md), [installation](docs/guide/install.md) | `commandsweb` builds an offline motion player and invokes the Node verifier. `tools/release.py` and `install.py` package and update signed macOS releases. |
| [gpusolve](docs/port/gpusolve.md) | `gpusolve` runs the steps of a simulation on the GPU, `gpuliquid` does water and honey with it, `gpusurface` their surfaces, `gpuburst` impacts with spray and steam, `gpufire` the air of fires and plumes, `gpuflare` their detail and light, `gpusteam` the light in dense smoke and steam, `gpusprite` particle sprites, and `gpuriver` rivers |
| [native](docs/port/native.md), [gpuwide](docs/port/gpuwide.md) | `film`, `filmparams`, `host`, `gpu`, `gpuwide`, `encode`, `exr`, `picture`, `preview*`, `capture*`, `videoin*`, `viewer*`, `media*` |

## Rules for every package

- Output depends only on the inputs. Seed randomness from the frame, pixel, sample and dimension with `num.hash2`.
- Tests go in `tests/NAME.vel` and call `fail("reason")` on a mismatch. An optional `tests/NAME.py` receives the stage directory and checks `out.txt` or files written there. Run `./velashot test NAME`.
- Port the numeric expectations from upstream's own tests where they exist and name the source file in a comment.
