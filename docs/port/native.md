# Native: GPU, export, preview and pictures

Everything here runs on macOS. `native/build.sh` compiles `native/mac/*.m` into `native/mac.a`, and the launcher calls it when a source has changed. Film programs link the archive through `host.link`.

## Coverage

| Upstream file | State |
| --- | --- |
| `host/encode/encoder.blood` | done: formats, presets, checks, backends on macOS |
| `host/encode/encode_ffmpeg.blood` | done for x264, x265, SVT-AV1, VP9, GIF. No nvenc, vaapi or Media Foundation, which are not on macOS |
| `host/encode/audio_copy.blood`, `velvet_master.blood` | not started |
| `host/viewer/preview.blood`, `player_common.blood` | partial: no beat keys, because our films have no named beats, and no beat or strip stills |
| `host/viewer/viewer_hud.blood`, `viewer_inspector.blood` | done in another layout, for one film |
| `host/viewer/viewer_annotate.blood` | partial: no box around the selected part and no side-by-side comparison |
| `host/viewer/viewer_orbit.blood`, `viewer_camera.blood` | partial: turn, lift, zoom, ground guard. No panning, no focus move and no picture that refines sample by sample |
| `host/viewer/viewer_pick.blood`, `viewer_selection.blood` | partial: the first surface, its material and point. No parts, because a World has none |
| `host/viewer/viewer_app*.blood`, `viewer_catalog`, `viewer_glb`, `viewer_swizzle`, `viewer_video`, `preview_dump` | not started |
| `host/capture/shutter.blood` | done in another way. See Differences |
| `host/capture/shutter_snap.blood` | not started |
| `host/capture/render_loop.blood`, `render_window_tests.blood` | partial: worker pool, read-ahead, ranges, held frames. No `--chunk` |
| `host/capture/render_resume.blood`, `render_resume_env.blood`, `render_resume_stage.blood` | partial: `--resume` for a whole film |
| `host/capture/frame_hash.blood` | partial: held frames are found by comparing pixels. No `--frame-hashes` |
| `host/capture/capture_png.blood` | partial: stills and crops in 8 bits. No transparent stills |
| other files of `host/capture` | not started |
| `host/io/exr_plate.blood`, `mac/linear_exr*.m`, `mac/exr_plate_mac.m` | partial: read and write single pictures. No image sequences, no DWA, PIZ, PXR24 or B44, and no tiles with mip levels |
| `host/io/media.blood`, `mac/image_mac.m` | done in `packages/picture` |
| `host/io/png16.blood`, `video_plate`, `video_source`, `audio_files`, `sfz_loader`, `take_source` and the caches | not started |
| `host/ffi/pick.blood` | done in `gpu.pick` |
| other files of `host/ffi` | not started. They drive liquid, particle and puppet kernels |
| `mac/avwriter*.m` | done in `writer.m`, without piecewise capture |
| `mac/shaders/canvas_film.metal.inc` | the conversions to video layouts, on the CPU in `frame.c` |
| `mac/pathtrace_blas_mac.m`, `pathtrace_exec_mac.m`, `pathtrace_ggx`, `pathtrace_light`, `pathtrace_svgf` | the parts that `packages/trace` has. The shader is a port of our CPU tracer, not of upstream's kernels |
| all other `mac/*.m`, `mac/shaders` and `src/gpu` | not started. The CPU packages cover some of them, such as grades and text |

## Command line

| Flags | Meaning |
| --- | --- |
| `--gpu` | Trace paths on the GPU. A scene with an unknown feature goes to the CPU with a line that names it. No GPU is an error |
| `--preview`, `--preview-shot FILE.png` | The window, or a picture of it. `--at`, `--size`, `--set` and `--gpu` work with both |
| `--preview-for MS` | For checks: open behind other windows, take no focus and close by itself |
| `--samples auto`, `--shutter-range A..B:N`, `--shutter-deg`, `--shutter-kernel` | The shutter |
| `--preset`, `--draft`, `--previs`, `--format`, `--backend`, `--crf`, `--kbps`, `--keyframes`, `--film-grain` | Movies |
| `--resume`, `--negative`, `--crop` with `--out` and `--scale`, `--fps` | Frames |

## Functions

```vela
// gpu
fn chosen() -> bool
fn device() -> Result
fn trace(mut c: u64[], w: u64[], plan: u64[], lut: u64[], digits: u64[], tune: u64[]) -> Result
fn refused() -> bool
fn render(mut c: u64[], w: u64[], mut plan: u64[], lut: u64[], digits: u64[], tune: u64[]) -> bool
fn reframe(mut cam: u64[], at: u64, yaw: f64, elevation: f64, distance: f64, lift: f64)
fn hit(w: u64[], cam: u64[], at: u64, aspect: f64, u: f64, v: f64) -> world.Hit

// picture
enum Use { Photo, Color, Data }
enum Weight { UltraLight, Thin, Light, Regular, Medium, Semibold, Bold, Heavy, Black }
fn load(path: string, use: Use) -> u64[]
fn read(data: u8[], use: Use, channels: u64) -> u64[]
fn probe(data: u8[], use: Use) -> Result<Info>
fn decode(data: u8[], use: Use, mut t: u64[]) -> Result
fn symbol(name: string, points: f64, weight: Weight, scale: f64, tint: texture.Rgba) -> u64[]

// exr
enum Packing { None, Rle, Zips, Zip }
fn probe(data: u8[], layer: string) -> Result<Info>
fn decode(data: u8[], layer: string, mut plate: u64[]) -> Result
fn load(path: string, layer: string, stageW: f64, stageH: f64) -> u64[]
fn encode(c: u64[], kind: u64, packing: Packing) -> u8[]
fn save(path: string, c: u64[], kind: u64, packing: Packing)

// encode
fn usual(format: Format) -> Settings
fn open(path: string, width: u64, height: u64, fps: u64, s: Settings, track: u64[], first: u64, frames: u64) -> Result<Movie>
fn frame(c: u64[], layout: u64) -> u8[]
fn add(m: Movie, data: u8[]) -> Result
fn close(m: Movie) -> Result
fn abort(m: Movie)

// host
fn rename(from: string, to: string) -> bool
fn tryWrite(path: string, data: u8[]) -> Result
```

`picture.Use` decides about color. `Photo` turns the profile into sRGB and applies the orientation. `Color` keeps the numbers of a color map and marks them sRGB. `Data` keeps the numbers and marks them linear. Call `picture` in `assets` or `setup`, never in a painter, because Apple's frameworks fail in a forked worker.

## Differences

- **GPU precision.** The GPU works in single precision, so long triangles need a larger ray offset, `n × (0x1.8p-17 × largest coordinate + 1e-6)`. Celadon at frame 57, 1080p and 48 samples, differs from the CPU by 0.0033 of 255 on average and by at most 34 at a few pixels of the silhouette. Only 0.0003 % of the values are off by more than 8.
- **Default encoder.** `.mp4` goes through AVFoundation when the login session has a screen, as upstream's `auto` does, and through ffmpeg otherwise. `.mov` is ProRes 4444 now and was H.264.
- **Adaptive shutter.** Upstream measures the rectangles of its layout. We have none, so `--samples auto` measures how far edges move in five pictures 480 pixels wide. The fixed taps of a film stay the default.
- **Resume.** It keeps converted frames beside the movie, with a stamp of the program, the parameters and the settings.
- **Dither** is white PCG noise, one value for each pixel and channel.
- **Preview.** Drafts use one shutter tap and at most four samples, at half size when full size cannot keep up. The camera turns around the point in focus, because our cameras keep no target. Below the ground guard the eye stops at a height of 0.04 while the angle goes on.
- **Pictures.** They keep 16 bits and the color under transparent pixels, where upstream goes through 8 bits and black. The orientation of a HEIC file is applied too.

## Checked

- Celadon, 1080p, 48 samples: 199 to 225 CPU seconds per frame (21 s with 10 processes) and 0.44 s per frame on the GPU of an M4 Pro. That is 53 s for the 120 frames.
- Copper Relay, 150 frames at 960×540: 3.7 s through AVFoundation, against 4.8 s through ffmpeg.
- The preview shows Copper Relay at about 58 pictures per second, and Celadon at about 25 on the GPU.
- All eleven formats, with ffprobe: codec, frame count, duration and color tags.
- **Not checked:** a movie that was interrupted and then finished with `--resume`. The finished frames of an interrupted run are kept, and an uninterrupted `--resume` run cleans up after itself, but a safety rule stopped the run that joins the two.
- **Not checked by ear or hand:** audible sound in the preview, and mouse and keys in a real window. The tests feed the same events into the window code, and a silent track drove the audio clock.

## Requests

### `packages/trace`: call the GPU

Without this hook `--gpu` changes nothing, and the preview can neither turn the camera nor pick a surface. Add `import gpu`, and in `render`, right after `digits = net(o.spp)`:

```vela
tune = array(4)
tune[0] = floatBits(fireflyLimit())
tune[1] = floatBits(normalSpread())
tune[2] = floatBits(depthSpread())
tune[3] = floatBits(coverage())
if gpu.render(mut c, w, mut plan, lut, digits, tune) { return }
```

`gpu.render` returns false unless the film runs with `--gpu`. It must run before the first ray, because it also changes the cameras in the plan for the preview.

### Rules for new features in `packages/trace` and `packages/world`

The GPU draws what the CPU tracer drew on 29 December 2026. It leaves a scene to the CPU when it meets anything else. That works as long as a new feature shows in one of these places:

- A material word after the first 12 that is not at the neutral value in `native/mac/surface.h`. The table covers every word of `packages/material`.
- World header words 9, 11, 12 or 13 to 31, or triangle word 19, that are not zero.
- Plan words 11 to 15, 31 or 47 to 63 that are not zero, or a plan that is not `64 + 2 × lights` words long.

A feature that shows in none of them, such as a new meaning for the first 12 material words or for a light record, needs a flag in one of the free plan words. Otherwise the GPU would draw a wrong picture. The firefly limit and the three spreads arrive as numbers, so they may change freely.

### Others

- `packages/meshio`: decode its `encoded` pictures with `picture.decode`. Use `Color` for base color and emission, and `Data` for the rest.
- `ARCHITECTURE.md`: add `gpu`, `encode`, `exr`, `picture` and `preview` to the package table, and correct "All rendering runs on the CPU".

## Language gaps

- **Objective-C sources.** `input a.m` in a link manifest gives `expected a C source, object, static archive or dynamic library`. A script has to build an archive first.
- **An extern cannot return words.** `extern fn words() -> u64[]` gives `[extern_type] external calls may return u64, i64, an owned string, u8[], Result, Result<u64> or nothing`. The caller makes the array and passes it as `mut`.
- **A Result cannot hold a buffer.** `Result<u64[]>` gives `[result_type] a Result can carry text, a Blob, a number, a bool, an enum or a struct`. A decoder needs one call for the size and one to fill the buffer.
- **C code that uses `vx_ok` or `vx_error`** links only into programs that use results themselves. Otherwise the linker reports `Undefined symbols: "_vx_ok"`. Inputs that every program links have to avoid both.
