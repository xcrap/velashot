# Native: GPU, export, preview, media and capture

Everything here runs on macOS. `native/build.sh` compiles `native/mac/*.m` into `native/mac.a`, and the launcher calls it when a source has changed. It also translates the shader for wide scenes again with `native/mac/shaders/translate.py`, when Python is there and a package that the shader comes from has changed. Film programs link the archive through `host.link`.

## Coverage

Paths are below `src/`.

### host/encode

| Upstream file | State |
| --- | --- |
| encoder.blood | done: formats, presets, checks, backends on macOS |
| encode_ffmpeg.blood | done for x264, x265, SVT-AV1, VP9, GIF. No nvenc, vaapi or Media Foundation, which are not on macOS |
| audio_copy.blood | done: `--audio-copy` and `mediacopy` |
| velvet_master.blood | done: `mediavelvet` |

### host/capture

| Upstream file | State |
| --- | --- |
| shutter.blood, shutter_snap.blood | done in another way, in `film`. See Differences |
| render_loop.blood, render_window_tests.blood | done: worker pool, read-ahead, ranges, held frames, `--chunk`, progress. The tests about a cache of layouts have nothing to test here |
| render_resume.blood, render_resume_env.blood, render_resume_stage.blood | done: `--resume` with `--render` and `--stills`. The stamp hashes rig and asset bytes plus the file contents of open movies, so replacing a movie at the same size and timestamp invalidates old frames |
| frame_hash.blood | done: `--frame-hashes`. Held frames are found by comparing pixels |
| capture_png.blood | done: `capturepng`, 8 or 16 bits, with or without alpha. Crops have 8 bits |
| scout.blood | done: `--scout`, `film.subject` and `capturescout` |
| golden.blood | done: `./velashot golden` and `capturegolden`, on the arithmetic of `verifygolden` |
| view_sheet.blood | done: `--views` |
| scene_reader.blood | done: `--session`, `--view-worker` and `--stills` with `--json` for its times. `--take-source` answers one request after another from a film that stays open. With `--negative` it does not write EXR files; `--stills` does |
| capture_post.blood, capture_post_bounds.blood, capture_mesh.blood | replaced: a painter draws straight into the canvas and calls the passes of `layer`, `effect`, `stamp` and `gradefilm` itself |
| seq_render.blood | replaced: `seq` holds the sounds, and the `sound` function of a film plays them with `sfx` and `mix.addVoice` |
| cinema_packet.blood | done by the `look` agent in `gradelook.params` |
| shot_install.blood | belongs to `scene/assembly`, which the `tracer` agent ports |
| verify_scene.blood, and the check at the start of render_loop.blood and render_resume.blood | done: `--render` and `--lint` with `capturerecord` and `capturelint`, on the rules of `verify` and `verifyaudio` |

### host/io

| Upstream file | State |
| --- | --- |
| video_plate.blood, video_source.blood | done: `videoin`. `tests/videoincolor` checks the color tags |
| exr_plate.blood | done: `exr` and `mediaexr`. Upstream refuses PIZ, PXR24, B44, DWA and tiles with mip levels, so there was nothing to port. `open_stream`, the picture of a running Blender, is `mediastream`. It speaks the protocol of the add-on with `medialive` |
| png16.blood | done: `capturepng` |
| media.blood | done: `picture` |
| take_source.blood | done: `--take-source` |
| audio_files.blood | done by `wav`, `audio.convert` and `mix.load`. Compressed files load with `videoin.sound` |
| sfz_loader.blood | done by the `audio` agent in `audiosfz` |
| asset_cache.blood | done: `mediacache` |
| material_cache.blood, material_pack.blood, cache_adapter.blood | done: `mediamaterial` |

### host/viewer

| Upstream file | State |
| --- | --- |
| preview.blood, player_common.blood | done: `preview`, with beat keys and strips |
| viewer_hud.blood, viewer_inspector.blood | done in another layout |
| viewer_annotate.blood | done: pins, strokes, reviews, the box around the selected part, and `--compare` side by side |
| viewer_orbit.blood, viewer_camera.blood | done: turn, slide, lift, zoom, ground guard, focus on the selection, pictures that get finer |
| viewer_pick.blood, viewer_selection.blood | done: `gpu.pick`. A part is an object of a wide scene, and in a plain one everything with the same material |
| viewer_app.blood, viewer_app_input.blood, viewer_app_ui.blood, viewer_catalog.blood | done: `viewer`, without commands from other programs. `worker` and `workercontrol` of the `commands` agent have those |
| viewer_glb.blood | done: `viewerglb` |
| viewer_video.blood, viewer_video_tests.blood | done: `viewerfile`, `mediafile`. Movies play without sound, as upstream |
| viewer_swizzle.blood | not needed: our pictures have one order of channels |
| preview_dump.blood, preview_dump_tests.blood | done: `--preview-shot`, `--strip`, and `--dump-layout` for films that draw with `packages/stage`. A film without a stage ends with a line that says so |

### host/ffi

| Upstream file | State |
| --- | --- |
| service.blood | replaced by `native/*.c`, `native/mac` and the packages above |
| pick.blood | done: `--pick` and `capturepick`. The light comes from `tracepick` of the `tracer` agent |
| gpu_host.blood | GPU copy of `stamp`, `layer`, `gradelens`, `gradefilm` |
| history3d.blood, temporal_merge.blood | GPU packets. `tracetime` does the work on the CPU for a film that calls it. `--temporal-merge` is in `film`, with `tracewindow` and `tracemerge` of the tracer |
| liquid_gpu.blood, liquid_surface.blood | GPU copies of `liquidsolver` and `fluidsurface` |
| particle_gpu.blood, particle_draw.blood | GPU copies of `particle` |
| puppet.blood | GPU copy of `rigpuppet` and `stagepuppet` |

### mac

| Upstream file | Vela |
| --- | --- |
| avwriter_*.m | `writer.m`, `frame.c`, `encode`. Pieces are `encode.piece`. The copy without the CPU is left out: workers send finished frames |
| video_reader*.m, take_reader | `video.m`, `videoin`. The last one plays the frames of another film: `--take-source` |
| image*.m, media_shared.m | `picture.m`, `picture` |
| linear_exr*.m, exr_plate, linear_plate, linear_seq_cache | `exr`, `mediaexr`, `mediastream` |
| plate_wire*.h and project/plate/plate_wire*.blood | `medialive`. The other files of `project/plate` are `platelive`, `platefreeze` and more of the `media` agent |
| linear_camera | `videoin.readScene`, and `projecthostlinear` for the checks |
| linear_writer | `encode`, ProRes 4444. Pixels go in as 16 bits, not as Y416 |
| linear_render, linear_stack | done elsewhere: `projecthostlinear`, `projectrenderlinear` and `projectlineardisplay`, see [linearview.md](linearview.md) |
| linear_optical | `gradelens.scatter` |
| plane_track, surface_track, cylinder_track, track_recovery | `mediaplane`, `mediasurface`, `mediacylinder`, `mediarecovery` |
| project_os | `files.m` with `mediafolder`, `picture.jpeg`, `picture.profile709`, `text.m` with `font` |
| viewer_mouse | `view.m` |
| text_anim, text_metrics, text_font_cache, text_face_table | `text.m`, `font`, `typeset` |
| bloom, cinema, hdr, lens | `gradebloom`, `gradefilm`, `gradeaperture`, `gradelens` |
| shutter | `film` |
| layer*, canvas_layer, canvas_mesh, lens_cards* | `layer` |
| fx_* | `effect` |
| canvas, canvas_4x, canvas_batch, canvas_encode, canvas_film, canvas_io, canvas_scene3d, metal_shared | `canvas`, `film`, `frame.c`. These manage GPU memory and passes |
| shader, shader_stamps, shader_ink | `stamp`, `stampink` and the other `stamp` packages |
| shader_custom, shader_custom_cache, field_history | replaced: Metal text at run time becomes a Vela callback, and a baked field a buffer |
| particle, puppet, liquid_sim, liquid_surface | `particle`, `rigpuppet`, `liquidsolver`, `fluidsurface` |
| pathtrace, _exec, _frame, _pipeline, _msl, _kernel, _blas*, _history*, _temporal | `gpu_trace.m` and `trace.metal` for plain scenes. `worldwide`, `tracewide` and `tracetime` for all others |
| pathtrace_ggx, _surface, _material, _openpbr, _fiber, _subsurface, _procedural, _texture | `bsdfwide`, `bsdffiber`, `tracesurface`, `material`, `traceskin`, `tracegrain`, `tracemap` |
| pathtrace_light, _studio, _environment, _medium, _air, _corona | `light`, `lighttree`, `lightdome`, `tracevolume`, `traceair`, `tracestellar` |
| pathtrace_restir, _photon, _probes, _aov, _reveal, _pick, _sampling | `tracereservoir`, `tracephoton`, `traceprobe`, `traceaov`, `tracereveal`, `tracepick`, `trace` |
| pathtrace_svgf, _resolve | `trace` and `tracetime`, as in the shared filters |
| pathtrace_groom, _leaf, _spheres* | `worldgroom`, `organicleaf`, `worldcast` |
| pathtrace_pyro, _fire*, _fluid, _plume*, _aether, _aether_trace, _cryo | `pyrofire`, `pyroflame`, `pyrobed`, `pyroair`, `pyroflare`, `pyrofield`, `tracefire` |
| pathtrace_sparse*, pathtrace_impact*, pathtrace_aether_r5, `Plume3D.impact` | `tracesmokebrick`, `tracesmokespray`, `tracesmokeburst`, `tracesmokeshot`, `tracesmokeorder`, see [matter.md](matter.md) |

Not ported anywhere, so far as the code shows:

| Upstream file | Why |
| --- | --- |
| mac/pathtrace_oidn_mac.m | done: `BLOODSHOT_DENOISE=oidn` on `oidn` and native/mac/gpu_oidn.m, see [oidn.md](oidn.md) |
| mac/pathtrace_ser_mac.m, the strips | sort rays and cut frames for the GPU. No picture depends on them |
| mac/pathtrace_chart_mac.m | an instrument for upstream's own tests |

### CPU frames and still pictures

The [Mac frame and image changes in Bloodshot](https://github.com/anomalyco/bloodshot/pull/1016) apply to two different inputs here.

- [Frame conversion](../../native/frame.c) reads the linear canvas once and writes RGB48, NV12, P010, AYUV16, BGRA8 or RGBA16 directly. That removes a 12-byte-per-pixel temporary, about 23.7 MiB at 1080p or 94.9 MiB at 4K. Large frames use 32-row bands. Forked workers stay single-threaded. A pair of rows shares the previous chroma samples, and the dither follows the original picture coordinates. [AVFoundation](../../native/mac/writer.m) copies large planes in parallel, respecting any padding between rows.
- [Still pictures](../../native/mac/picture.m) with compatible 8-bit RGB or gray samples go straight from ImageIO bytes to texture words, including straight alpha. A lookup preserves the exact value of each byte divided by 255. Color conversions, rotated photos, higher depths and other layouts retain the vImage path.

Run `./velashot test casesencode encode picture` to check the six layouts against saved byte digests, including in a fork, decode large ProRes alpha frames, and check the texture channels.

## Command line

| Flags | Meaning |
| --- | --- |
| `--gpu` | Trace paths, solve simulations and paint sprites on the GPU, see [gpusolve.md](gpusolve.md) for the last two. A scene with an unknown feature goes to the CPU with a line that names it. No GPU is an error |
| `--preview`, `--preview-shot FILE.png` | The window, or a picture of it. `--at`, `--size`, `--set` and `--gpu` work with both |
| `--preview-for MS` | For checks: open behind other windows, take no focus and close by itself |
| `--compare FILE` | A picture or movie beside the film in that window |
| `--describe` | Size, length, beats and parameters as JSON |
| `--params-json FILE` or `{...}` | Parameters as a JSON object, of every kind. The order is `BLOODSHOT_PARAMS`, this, `--set` |
| `--set NAME=VALUE` | A number, `1500ms` or `+20ms`, `true`, `#ff8000` or `#ff800080`, a text, one of the choices, or `[1,2,3]` for a point |
| `--pick X,Y`, `--pick-dist LIST` | What a pixel of the 3D scene shows and which light reaches it. With `--at`, `--size`, `--json`. Needs `./velashot run` |
| `--dump-layout TIME[,TIME...]` | Where the text and boxes of a stage are at these times. With `--size`, `--set` and `--json`. Needs `./velashot run`, because `capturelayout` prints the report in a program of its own |
| `--export-glb FILE.glb` | The 3D scene at `--at` for other programs, with `--set` and `--json`. Needs `./velashot run`, because `captureglb` writes the file in a program of its own |
| `--stills DIR --json` | One line of JSON instead of text: the time to open the film, and for each picture its frame, the time to paint and the time to write it in nanoseconds. `proof_slice --trace` prints them |
| `--lint` | Check every frame and the mix. Status 0 when clean, 1 with findings. With `--json`, `--fail-fast`, `--no-audio`, `--loop`, `--from`, `--to`, `--beat`, `--chunk`. The same as `./velashot verify FILM` |
| `--lint --no-pixels` | Only what comes before a render: the 2D rules, the 3D scenes and the sound, at the size and rate of the render, without painting. Status 1 with a finding. For a farm, which checks once and not on every Mac |
| `--no-verify` | `--render` without that check. The preset `previs` has it too |
| `--scout` | Where the marks of `film.subject` are, with `--from` and `--to`, as JSON |
| `--around NAME`, `--pad TIME` | With `--render` or `--strip`: the action of `film.action`, and a margin |
| `--trace-detail 1` or `2` | 2 paints the picture at twice the size and averages four pixels to one in linear light, before `finish`. It takes about four times as long. Not in the preview or a viewer |
| `--aov-dir DIR`, `--aov NAMES` | The parts of every 3D picture as linear EXR files, `DIR/f12_albedo.exr` and so on. See "Layers of a 3D picture" |
| `--no-dither` | Movies without the noise that hides steps in smooth colors. Stills never have it |
| `--match-render` | `--still` at the time of the frame. Without it, `--still` and `--crop` draw the exact time of `--at`, as in 106ms, also between two frames. `--stills` always takes the frame |
| `--temporal-merge 0`, `1` or `2` | Adds the samples of one or two frames on each side, moved to where their surfaces are now, before the denoiser. It keeps to the cuts and whips of the film, and `--loop` goes on from the last frame to the first. One process paints all frames with all `--jobs`. A film without a 3D scene gets slower and a note that nothing changed. Not in the preview or a viewer |
| `--samples auto`, `--shutter-range A..B:N`, `--shutter-deg`, `--shutter-kernel` | The shutter |
| `--preset`, `--draft`, `--previs`, `--format`, `--backend`, `--crf`, `--kbps`, `--keyframes`, `--film-grain` | Movies |
| `--resume`, `--negative`, `--crop` with `--out` and `--scale`, `--fps` | Frames |
| `--beat NAME`, `--chunk K/N` | One beat of the film, or one of N parts that meet on whole seconds. Also for `--lint` and `--strip` |
| `--beats DIR` | A still for every beat and one halfway to the next |
| `--strip FILE.png` | A contact sheet, with `--frames` 2 to 32 (12) and `--cols` 1 to 8 (4) |
| `--views YAW:ELEVATION:DISTANCE:FOCUS:PUPIL:LIFT,...` | With `--still` or `--stills`, one picture with several cameras. A semicolon starts a new row. Fields may be left out from the end |
| `--transparent`, `--deep` | Alpha in stills, ProRes 4444 and VP9, and 16-bit PNG |
| `--frame-hashes` | SHA-256 of every frame that the encoder gets, on standard error |
| `--audio-copy FILE` | This sound without encoding it again |
| `--take-source WxH FILE` | For another program: one frame for every line of JSON on standard input |
| `--session` | Stay open: a line of JSON in and one out, for `params`, `set`, `undo`, `render` and `quit`, as `commandssession` describes. The scene is built again only when a picture needs other parameters. `render` takes `rect` or `object` for a part, see "Parts of a picture in a session" |
| `--view-worker WxH FILE` | Stay open for a viewer, as `worker` describes: `info`, `render` with a turned camera, `select`, `pick`, `export_glb` and `quit`. `workerchild` starts it |

| Setting | Values | Meaning |
| --- | --- | --- |
| `BLOODSHOT_SPP` | 1 to 1024 | Samples of a pixel, unless `--spp` says so |
| `BLOODSHOT_BOUNCES` | 1 to 32 | Bounces of a path |
| `BLOODSHOT_ADAPTIVE_ERROR` | 0 to 0.5 | The error at which a pixel gets no more samples. 0 gives all of them |
| `BLOODSHOT_FILTER_GLOSSY` | 0 to 10 | Blurs reflections of reflections |
| `BLOODSHOT_LIGHT_TREE` | `auto`, 0, 1 | Chooses lights through a tree |
| `BLOODSHOT_DENOISE` | 0 to 6, `oidn` | Passes of our own filter, or Intel's. Without its library the film stops before it builds its scene and names the places where it looked |
| `BLOODSHOT_GPU_INFO` | any | A line on standard error for each picture: "stages: f12 plan_ms=… trace_ms=… merge_ms=… denoise_ms=… overlay_ms=… paint_ms=… total_ms=…", and one for `finish` |

They go before the numbers of the film and hold for every 3D scene in it. The first six are part of the key of `--resume`. A value out of range is an error with upstream's text, also for a film without a 3D scene, except in `BLOODSHOT_DENOISE`, where upstream ignores it. `filmswitch` reads them and hands them to `tracecontrol`.

| Launcher | Meaning |
| --- | --- |
| `./velashot view [FILM or FILE...]` | The viewer. Without names it lists the films in the project root |
| `./velashot golden [FILM] [--update]` | Whether the beats still look as in `goldens/FILM.txt`, and whether two runs give the same bits |
| `./velashot NAME` | Any tool of `tools/run.sh`, such as `track`, `review` or `qa` |

## Functions

```vela
// film: parameters with a type, in `controls`. The names are those of commandsparams, and
// `film.control` stays the plain number that it was
fn time(mut knobs: dict, mut notes: stringVector, name: string, initial: u64, low: u64, high: u64, note: string)
fn float(mut knobs: dict, mut notes: stringVector, name: string, initial: f64, low: f64, high: f64, unit: string, note: string)
fn integer(mut knobs: dict, mut notes: stringVector, name: string, initial: i64, low: i64, high: i64, unit: string, note: string)
fn boolean(mut knobs: dict, mut notes: stringVector, name: string, initial: bool, note: string)
fn tint(mut knobs: dict, mut notes: stringVector, name: string, initial: string, note: string)
fn label(mut knobs: dict, mut notes: stringVector, name: string, initial: string, low: u64, high: u64, note: string)
fn choice(mut knobs: dict, mut notes: stringVector, name: string, initial: string, options: string, note: string)
fn point(mut knobs: dict, mut notes: stringVector, name: string, initial: vec.V3, low: f64, high: f64, unit: string, note: string)
fn domain(mut knobs: dict, name: string, d: commandsparams.Domain)

// film: their values, in `setup` and `sound`. `knob` reads every number, also a time in ms
fn whole(knobs: dict, name: string) -> i64
fn on(knobs: dict, name: string) -> bool
fn ink(knobs: dict, name: string) -> color.Rgb
fn inkAlpha(knobs: dict, name: string) -> f64
fn words(knobs: dict, name: string) -> string
fn place(knobs: dict, name: string) -> vec.V3

// filmparams: the same dictionary for a program that steers a film
fn set(mut knobs: dict, edit: string) -> Result<bool>
fn literal(knobs: dict, name: string) -> string
fn names(knobs: dict, mut out: stringVector)
fn learn(doc: string, mut knobs: dict) -> Result<bool>

// preview: between that dictionary and an open window
fn values(s: u64[], mut knobs: dict)
fn assign(knobs: dict, mut s: u64[], mut p: u64[])

// videoin: the time of the first picture on the clock of the movie, in nanoseconds
fn begins(movie: u64) -> u64

// film
fn beat(mut notes: stringVector, name: string, ms: f64)
fn beatAt(mut notes: stringVector, name: string, knob: string)
fn action(mut notes: stringVector, knob: string, ms: f64)
fn transparent() -> bool
fn scouting() -> bool
fn subject(name: string, cam: u64[], c: u64[], points: u64[])
fn jobs() -> u64

// host: rows of one frame in several processes, and lines from other programs
fn crew(jobs: u64, top: u64, bottom: u64, span: u64) -> u64
fn crewRow(crew: u64) -> u64
fn crewJoin(crew: u64, mut data: u64[], base: u64, stride: u64)
fn args() -> u64
fn ask(command: string) -> Result
fn askWithin(command: string, ms: u64, keep: u64) -> Result
fn waitWithin(pid: i64, ms: u64) -> Waited
fn now() -> u64
fn line(limit: u64) -> Result
fn cut() -> bool
fn reply(words: string)
fn say(line: string)
fn jot(line: string)
fn jotted() -> string
fn setting(name: string) -> string
fn sha256(data: u8[]) -> string
fn hashFile(path: string) -> Result
fn realPath(path: string) -> Result
fn readLink(path: string) -> Result
fn setMode(path: string, bits: u64) -> bool
fn rename(from: string, to: string) -> bool
fn tryWrite(path: string, data: u8[]) -> Result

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
fn jpeg(c: u64[], quality: f64) -> Result<Blob>
fn profile709() -> Result<Blob>
fn symbol(name: string, points: f64, weight: Weight, scale: f64, tint: texture.Rgba) -> u64[]

// exr
enum Packing { None, Rle, Zips, Zip }
fn probe(data: u8[], layer: string) -> Result<Info>
fn decode(data: u8[], layer: string, mut plate: u64[]) -> Result
fn load(path: string, layer: string, stageW: f64, stageH: f64) -> u64[]
fn encode(c: u64[], kind: u64, packing: Packing) -> u8[]
fn save(path: string, c: u64[], kind: u64, packing: Packing)

// mediaexr: a still, a pattern such as beauty_%06d.exr, or one path per line
fn still(path: string, layer: string) -> Result<Sequence>
fn pattern(spec: string, origin: i64, count: u64, layer: string) -> Result<Sequence>
fn list(paths: string, layer: string) -> Result<Sequence>
fn plate(s: Sequence, picture: u64) -> u64[]
fn present(mut c: u64[], s: Sequence, picture: u64, stops: f64)

// mediastream: the same from a Blender that is running with the stream-plate add-on
fn open(session: string, origin: i64, count: u64, layer: string, settings: string) -> Result<Stream>
fn present(mut c: u64[], s: Stream, picture: u64, stops: f64)
fn prepared(s: Stream, width: u64, height: u64) -> Result<mediaexr.Sequence>

// medialive: its protocol, with the trees of projectdoc
fn sessionInfo(mut d: vector, session: string, wantDigest: bool, camera: string, seconds: f64) -> Result<u64>
fn renderFrame(mut d: vector, session: string, body: u64, seconds: f64) -> Result<u64>
fn renderSequence(mut d: vector, session: string, body: u64, seconds: f64) -> Result<u64>

// encode
fn usual(format: Format) -> Settings
fn open(path: string, width: u64, height: u64, fps: u64, s: Settings, track: u64[], first: u64, frames: u64) -> Result<Movie>
fn piece(path: string, width: u64, height: u64, fps: u64, s: Settings) -> Result<Movie>
fn openRated(path: string, width: u64, height: u64, rateNum: u64, rateDen: u64, s: Settings, track: u64[]) -> Result<Movie>
fn pieceRated(path: string, width: u64, height: u64, rateNum: u64, rateDen: u64, s: Settings) -> Result<Movie>
fn frame(c: u64[], layout: u64) -> u8[]
fn add(m: Movie, data: u8[]) -> Result
fn close(m: Movie) -> Result
fn abort(m: Movie)

// videoin
fn load(path: string) -> u64
fn open(path: string) -> Result<Source>
fn source(movie: u64) -> Source
fn tags(movie: u64) -> Tags
fn frameAt(movie: u64, ns: u64) -> u64
fn startOf(movie: u64, frame: u64) -> u64
fn read(movie: u64, ns: u64, upright: bool, mut c: u64[]) -> Result<u64>
fn readScene(movie: u64, ns: u64, upright: bool, mut c: u64[]) -> Result<u64>
fn plate(movie: u64, ns: u64) -> u64[]
fn draw(mut c: u64[], movie: u64, ns: u64, x: f64, y: f64, w: f64, h: f64, alpha: f64)
fn drawClipped(mut c: u64[], movie: u64, ns: u64, x: f64, y: f64, w: f64, h: f64, clipX: f64, clipY: f64, clipW: f64, clipH: f64, alpha: f64)
fn sound(path: string, rate: u64) -> u64[]

// capture, capturepng, capturescout, capturegolden, capturepick
fn timecode(ns: u64) -> string
fn slug(name: string) -> string
fn chunk(first: u64, stop: u64, fps: u64, k: u64, n: u64) -> Range
fn sheet(path: string, count: u64, cols: u64, height: u64, tiles: u8[], labels: stringVector) -> Result
fn picture(c: u64[], deep: bool) -> u8[]
fn encode(data: u8[], width: u64, height: u64, channels: u64, deep: bool) -> u8[]
fn seen(cam: u64[], aspect: f64, points: u64[]) -> u64[]
fn record(mut l: u64[], frame: u64, b: u64[], w: f64, h: f64) -> Result<bool>
fn zoomTo(b: u64[], fill: f64) -> f64
fn check(film: string, dir: string, path: string, out: string, update: bool) -> Result
fn probe(w: u64[], plan: u64[], x: u64, y: u64, wide: u64, high: u64) -> u64[]
fn json(p: u64[], far: vector) -> string

// mediacopy, mediavelvet
fn join(video: string, sound: string, temp: string, out: string, skipNs: u64) -> Result
fn score(sub: f64) -> u64[]
fn mix(sub: f64, gong: f64) -> u64[]
fn write(path: string, sub: f64, gong: f64)
fn report(sub: f64, gong: f64) -> string

// mediacache: start a key, add what the asset depends on, take its name, then store or fetch
fn root() -> string
fn start(mut k: byteVector, recipe: string, schema: u64)
fn number(mut k: byteVector, x: u64)
fn real(mut k: byteVector, x: f64)
fn source(mut k: byteVector, path: string) -> Result
fn name(k: byteVector) -> string
fn putWords(root: string, name: string, w: u64[]) -> Result
fn words(root: string, name: string) -> u64[]
fn putMesh(root: string, name: string, m: u64[]) -> Result
fn meshOf(root: string, name: string) -> u64[]
fn prune(root: string, most: u64) -> Result<u64>

// mediamaterial: tiles of materials kept on disk, and folders of scanned maps
fn swatch(mut maps: vector, folder: string, kind: materialcatalog.Kind, w: u64, h: u64, seed: u64, workers: u64) -> u64[]
fn bake(mut maps: vector, folder: string, kind: materialcatalog.Kind, w: u64, h: u64, unit: f64, seed: u64, workers: u64) -> u64[]
fn pack(mut maps: vector, slug: string, mut sw: u64[]) -> Result

// mediafolder: folders held open, so a path cannot change under a program
fn open(path: string) -> Result<Folder>
fn names(f: Folder, mut out: stringVector) -> Result
fn read(f: Folder, name: string, limit: u64) -> Result<Blob>
fn write(f: Folder, name: string, data: u8[]) -> Result
fn place(from: Folder, name: string, to: Folder, other: string) -> Result
fn lock(f: Folder, hold: Hold) -> Result
fn tryLock(f: Folder, hold: Hold) -> Result<bool>
fn unlock(f: Folder)
fn lineEnds(words: string, mut out: vector) -> Result
fn characterEnds(words: string, mut out: vector) -> Result

// mediaplane, mediasurface, mediacylinder, mediarecovery: open one, then advance it
// with every gray frame. The readers of the results are named at the top of each.
fn open(width: u64, height: u64, region: track2d.Region, reference: u64, polygon: u64[]) -> u64[]
fn advance(mut t: u64[], frame: u64, gray: u8[]) -> Status
fn open(width: u64, height: u64, region: track2d.Region, axis: u64) -> u64[]
fn open(width: u64, height: u64, art: track2d.Region, axis: u64, wall: Wall, gap: u64) -> u64[]
fn open(gray: u8[], width: u64, height: u64, region: track2d.Region) -> u64[]
fn advance(mut t: u64[], gray: u8[]) -> track2d.Problem
```

`picture.Use` decides about color. `Photo` turns the profile into sRGB and applies the orientation. `Color` keeps the numbers of a color map and marks them sRGB. `Data` keeps the numbers and marks them linear. Call `picture` in `assets` or `setup`, never in a painter, because Apple's frameworks fail in a forked worker.

A film declares its beats in `controls`. `film.beat` takes a time and `film.beatAt` the name of a parameter in milliseconds, so the beat follows the parameter. `film.action` says how long the thing lasts that a parameter starts. A film that draws a background leaves it out when `film.transparent()` is true.

Load a movie in `setup` with `videoin.load` and draw it in the painter. A film that opened a movie gets workers that start again instead of forked ones, so its decoder works in each of them.

`videoin.readScene` is `videoin.read` with the light of the scene: the exact inverse of the Rec. 709 camera curve, as in upstream's `linear_camera`, with values below 0 and above 1. It takes opaque pictures with ten bits and Rec. 709 tags and refuses all others.

`videoin.sound` gives the same bits every time for AAC and HE-AAC too. AVAssetReader alone does not: its samples differ by about 1e-6 from run to run, and by 5e-5 for HE-AAC. So `video.m` decodes such a file a second time with AudioConverter and takes those samples where both agree. HE-AAC with parametric stereo (version 2) can still differ in some runs.

The launcher builds a film only when something changed: a module that it uses, the native half, or the compiler. It compares checksums and not dates, because a file that is moved into place can be older than the film. The list is `.build/.FILM.parts`, and deleting it forces a build. An up-to-date film starts after about 0.4 s instead of 3.5 s on a busy Mac.

`--lint` of a film that uses `packages/stage` runs the 2D rules of `verify` on what the stage draws, at the real size, frame rate and shutter of the film. Then it looks at the pixels at 480x270 for broken values and one-frame pops, and checks the sound with upstream's limits: -24 to -12 LUFS, a true peak of at most -1 dBTP and no clipped sample. Each finding is one line with its time, its frames, the rule, the item and the reason. `--json` prints upstream's report on one line. `groups` in it holds the same lines, and `pixels` the second check. Any other film gets the pixel check and a warning when the mix clips, and a line says that the 2D rules did not run.

`--render` starts with the same rules for its own frames, without looking at pixels, and stops with "pre-render verify failed" and the first finding. No movie file is opened before that. 3D scenes of `packages/tracewide` are checked and not painted, so the check of the five root films takes under a second. The film draws in workers that leave records in `TMPDIR`, and `tools/run.sh lint --check` reads them, so a film needs its checkout: `VELASHOT_ROOT`, or the folder above `.build`. A film without `packages/stage`, `packages/tracewide` and sound has nothing to check. The launcher's list beside the film, `.build/.FILM.parts`, says which packages it has, and without the list everything is drawn once.

**Layers of a 3D picture.** `--aov-dir DIR`, or `BLOODSHOT_AOV_DIR`, has `trace`, `tracewide` and `tracetime` write what they know beside the light: `albedo`, `normal`, `roughness`, `depth`, `diffuse`, `specular` and `id`. `--aov NAMES`, or `BLOODSHOT_AOV`, chooses with commas between the names. Scenes of `tracewide` also have `volume`, `sky`, `transmittance`, `matte`, `group0` to `group7`, `position` and `motion`, and `light_groups` means all eight groups. `velashot measure aov-sheet DIR 12 OUT.png` shows them on one page.

- With `--stills DIR --aov NAMES` they go beside the pictures, for the farm. A program that names layers waits for them, so stills with `--aov` end with status 1 when a frame lacks one, and `--resume` paints a frame again that does. Without `--aov`, and in movies, a frame leaves out what it cannot give, because a title card has no 3D scene.
- The picture is the same to the bit. With `--gpu`, without a denoiser or with `--temporal-merge` the scene is traced a second time for them.
- A frame with several shutter samples writes the layers of its last one. With `--trace-detail 2` they have twice the size of the picture. Scenes without passes of the denoiser have no `diffuse` and `specular`, as upstream.
- Not in a window, a viewer or `--lint`, and `--aov` not with `--views`.

**Parts of a picture in a session.** `{"cmd":"render","at":"f12","out":"a.png","rect":[x,y,w,h]}` traces only these pixels, and `"object":2` those that an object covers now or covered in the picture before, with a margin of 8 pixels or `pad`. The number is that of `--pick`: objects of a `worldwide` scene count from 1, and in a plain scene it is the material, from 0. The rest of the picture stays as it was, and the finish gets the light of the picture before around the part.

- The first picture, another time, an EXR file, another camera, a film without a 3D scene and `--temporal-merge` need the whole frame. `fallback_reason` says which it was, in upstream's words. `scene_reveal` is ours.
- `stale_reasons` says why pixels outside the part may be old. Upstream lists `post_bloom_or_grade` and `overlay_2d` whenever a film has such a thing. Here they stand only when the finish or the 2D really changed a pixel outside.
- The painter runs twice for each picture with a 3D scene: once to find the part and the 2D, without tracing, and once to draw.
- `--crop` still traces the whole frame, because the finish needs the light around the part. Upstream traces only the part.

`film.rate()` gives the frame rate of the run, for painters whose motion counts frames, such as `kitcode.show`. With a fixed 60 in its place, a draft at 30 frames a second lets go of the pixel grid too fast, which the rules find.

A film says where it means a hard cut with `film.hardCut(mut notes, ms)` or `film.hardCutAt(mut notes, "parameter")`, and a move too fast to follow with `film.whip(mut notes, from, to)`. Call them in `controls`. Without them, everything that changes at a cut counts as a pop. `--lint` reads them, and so does the shutter: the taps of a frame stay inside its shot, as in upstream's `shot_window.blood`, and the automatic number of taps does not look at frames of another shot. A painter that blurs by itself, with one tap, has to look after its cuts itself.

What a stage leaves for the rules is described in `capturerecord`. `stage.base` and `stagelens.showBy` call it, so films that call `stage.base` and `stage.top` themselves are recorded too. Every worker writes a file of its own below `.build/pick`, and the launcher removes them. When a frame shows several stages, each one is checked as a film of its own, in the order in which they are drawn.

The 2D rules and the check before a render never paint a 3D scene, whichever package draws it: they run between `tracecontrol.look(true)` and `look(false)`, as `--scout` and `--dump-layout` do. The two pixel rules of `--lint` need a picture. They give 3D scenes 4 samples, say so in the output, and write `samples_3d` in the JSON. `--spp N` takes another number.

`host.size`, `host.readPart` and `host.hostReadWords` read a part of a file.

`host.askWithin` is `host.ask` with a limit in milliseconds and with the number of bytes of an error text to keep, 600 in `ask`. A program that takes longer is stopped with everything that it started. `host.waitWithin` waits for a worker in the same way and says `Good`, `Failed` or `Late`. A late one still runs and may be waited for again. `waitWithin` with 0 only looks.

`host.now` counts nanoseconds, for measuring. `net.now` has milliseconds.

`film` makes the folder of any file that it writes.

`film.jobs()` tells the `finish` function of a film how many processes it may use on this frame, for passes such as `gradefilm.finishBy`. The painter has the same number in `shot.jobs`. It is 1 when every processor already has a frame of its own.

`host.run`, `host.ask` and the workers take a command of any length that macOS allows. The limit of 127 arguments is gone.

`mediafolder.lock` holds a folder against other programs, shared or alone. Saving a project holds its folder alone and packing holds it shared, so a pack never reads half a save.

A film that draws a live stream opens it without asking anybody. Drawing asks the add-on, which needs `~/.stream-plate/sessions/NAME.json`. Without a session, or with another file or scene open in it, the film ends with the reason. For a whole film, `mediastream.prepared` asks for all frames in one request.

`host.hostNote` and `host.hostNoted` are 192 numbers that packages leave for each other inside one process. The list above `hostNote` in `packages/host/host.vel` says who uses which. Take a free one and add it to that list: two packages with the same number break each other silently.

`host.crew` hands the rows of one frame to several processes and brings the results back. Everything between `crew` and `crewJoin` runs in each of them, so a row must not read what the same loop writes, and nothing but the rows comes back. A crew costs about 15 ms, so it pays for passes above about 30 ms.

## Differences

- **GPU precision.** The GPU works in single precision, so long triangles need a larger ray offset, `n × (0x1.8p-17 × largest coordinate + 1e-6)`. Celadon at frame 57, 1080p and 48 samples, differs from the CPU by 0.0033 of 255 on average and by at most 34 at a few pixels of the silhouette. Only 0.0003 % of the values are off by more than 8.
- **Default encoder.** `.mp4` goes through AVFoundation when the login session has a screen, as upstream's `auto` does, and through ffmpeg otherwise. `.mov` is ProRes 4444 now and was H.264.
- **Adaptive shutter.** Upstream measures the rectangles of its layout. We have none, so `--samples auto` measures how far edges move in five pictures 480 pixels wide. The fixed taps of a film stay the default.
- **Takes.** The runner compares the parameters of two requests to decide whether the scene is built again. Upstream leaves that to each film.
- **Velvet score.** The quality check is `mediavelvet.report` and not an environment variable. The tail of the track itself is silent too.
- **Resume.** It keeps converted frames beside the movie, with a stamp of the program, the parameters and the settings. Each frame ends with its SHA-256, so one that is cut short or damaged is painted again.
- **GIF colors.** Upstream makes the palette from what changes between two frames (`stats_mode=diff`), so the color of something that appears late and then stays can be missing. Here it comes from whole frames (`stats_mode=full`). This differs on purpose. GIFs and `.rgb.mov` movies get 8-bit pixels as in upstream, so an `.rgb.mov` made with `--no-dither` equals the stills.
- **Dither** is white PCG noise, one value for each pixel and channel.
- **Merged frames.** `--temporal-merge` of upstream works on Metal only. Here it works with and without `--gpu`, in stills, strips, movies, `--lint` and sessions. The light of the neighbor frames stays in memory between two frames, in `host.hostRawKeep` and the functions beside it.
- **Finer pictures.** `--trace-detail 2` of upstream traces only the 3D scene at twice the size, on Metal, and ignores the flag elsewhere. Here text and shapes are painted at twice the size too, and it works with and without `--gpu`.
- **Sessions.** Every picture is the one that `--still` gives, with the shutter of the film. Upstream takes one tap. `--samples 1` does the same here. A request for a part of the picture gets the whole one, and the answer says so.
- **Times of stills.** Several processes paint at once, so the times of the pictures add up to more than `elapsed_ns`. `--jobs 1` gives one after another. `meshes`, `vertices` and `triangles` are those of the largest scene in the pictures. They are zero for a film without one, and a vertex counts once for every triangle that has it, because scenes store corners and not vertices.
- **Parameters.** Upstream's film reads its values while it draws. Here `setup` and `sound` get all of them in one dictionary and put what the painter needs into the rig. A text has at most 4096 bytes. The window shows a time or a number as a slider, a color as four, a switch, choices, and a field for a text: Return or Tab ends it, Option-Return is a new line, Escape drops it. Upstream's windows have no controls for parameters.
- **Export of a scene.** An object that was placed is one node, and instances of one mesh share it. A plain scene has no objects, so its nodes are the materials. Lamps, light cards, balls, panes and smoke stay out, and hair is refused, as upstream.
- **Pick.** The report names no `draw_index` and no mesh. A lamp has a `light_index` of its own, because lamps are not objects here.
- **Scout.** It paints small pictures without tracing them. Upstream bakes fire, smoke and water when a frame is painted, so its scout never does. Here they are part of `setup`. `pyrofire.advance` and `pyroair.advance` do nothing then, because `host.scouting()` tells them. For anything else that is slow and moves no subject, `film.scouting()` is true in `setup`: `if !film.scouting() { … }`.
- **Lint.** The report has upstream's names and limits, plus `groups`, `pixels` and, for several stages in a frame, `stages`. The contrast rule knows a look from `stagegrade.set` and of it only the pool of light, as upstream. It does not know which of `display` and `develop` the film calls in `finish`, and sees nothing of a film that calls `gradefilm` itself. What a film paints under its stage is unknown to it too, so a film says it with `stage.ground`.
- **Golden.** The tiles are packed with zlib, not zstd, so files of upstream do not fit. "In-process" means one run of the film, whose workers are processes too.
- **Preview.** Drafts use one shutter tap and at most four samples, at half size when full size cannot keep up. A picture at rest gets finer in steps of 4, 8, 16, 32 samples and so on up to all of them, and the line below it says how many there are. Each step goes on from the light of the one before, so all steps together trace as much as one render, and the last one is that render to the bit. With `--gpu`, and in pictures of more than about 870,000 pixels, every step begins again, so each has four times the samples of the last. Another frame, a parameter, the camera, a click without a free worker, playing and closing the window stop a picture in work. Drafts go on. A film without a 3D scene, or one that exposes on its own, comes in one step. The camera turns around the point in focus, because our cameras keep no target. Below the ground guard the eye stops at a height of 0.04 while the angle goes on. The right button slides the camera, and with Shift it lifts it. N hides the names, because L is the loop.
- **Viewer.** Every film or file runs in a process of its own, so one that fails does not take the window along. The library lists the films in the project root. A GLB gets the exposure and vignette of upstream's studio, without its grain and ambient pool.
- **EXR.** Relative paths work. Some headers that upstream refuses load here: a wrong line order, a pixel shape that is not square, channels out of order, names that are too long.
- **Pictures.** They keep 16 bits and the color under transparent pixels, where upstream goes through 8 bits and black. The orientation of a HEIC file is applied too.
- **Caches.** Files of `mediacache` hold doubles and carry version 2, so upstream's do not load. `mediamaterial` rounds a tile to the stored bits on the first run too, so the first and second runs of a film agree.
- **Trackers** work in doubles and agree with upstream to about five digits.
- **Pieces** are written under a temporary name and then renamed.
- **Live streams.** A record of a session must have exactly the fields that upstream's project commands accept. Upstream's films also take a record with other fields. A film asks for one frame at a time, and upstream's movies ask for all of them, which is `prepared` here.

## Tests

`./velashot test host film filmtyped filmcuts filmscout filmverify filmswitch filmsession published worker`, then `casesresume casesencode casesshutter`, then `capture capturescout capturegolden capturepick videoin videoincolor mediacopy`, then `launcher capturelayout capturelint captureflags captureglb filmfinish filmmerge medialive mediastream`, then `mediaexr mediafolder mediacache mediamaterial mediaplane mediasurface mediacylinder mediarecovery`, then `encode exr picture preview previewcamera viewer`. The launcher runs 6 tests at the same time. `VELASHOT_TEST_JOBS` changes that.

## Checked

- Celadon, 1080p, 48 samples: 199 to 225 CPU seconds per frame (21 s with 10 processes) and 0.44 s per frame on the GPU of an M4 Pro. That is 53 s for the 120 frames.
- Copper Relay, 150 frames at 960×540: 3.7 s through AVFoundation, against 4.8 s through ffmpeg.
- The preview shows Copper Relay at about 58 pictures per second, and Celadon at about 25 on the GPU.
- All eleven formats, with ffprobe: codec, frame count, duration and color tags.
- An interrupted movie that `--resume` finished: Copper Relay, 40 frames at 1280×720, stopped after 16. The file has the same bytes as one that nobody stopped. `tests/capture.py` repeats this with ProRes, whose files differ only in the time they were made.
- Movies as input: 13 clips that ffmpeg made with different color tags, against formulas in Python. The mean error is at most 0.00024. Numbered H.264, HEVC and ProRes clips at 59.94 frames per second, read in order, at random and backwards.
- `videoin.readScene` on three 10-bit HEVC clips from ffmpeg, 4:2:0, 4:2:2 and full range, against the formula in Python: at most 3e-7 off, for light from -0.17 to 3.3.
- `videoin.sound` in 40 new processes on seven clips of up to 5.5 s: AAC in stereo, mono and 5.1, with a late start, with a cut, at 44.1 kHz, and HE-AAC. Every clip gave the same bits 40 times. HE-AAC version 2 gave three results in nine runs.
- `--pick` against pictures of `tracewide` and `trace`: the light in the report is within 3 % of the light in the picture, for all kinds of lamps, a dome, a glowing panel and a plain scene.
- `--scout` on the bowl of Celadon gives the frames that Bloodshot publishes: fastest at 46 and tightest at 92, or 52 and 98 with a later lift.
- `host.crew` gives the same bits as a plain loop with 1, 4, 10 and 64 workers. A pass of 498 ms at 1080p took 156 ms with 4 workers and about 80 ms with 10.
- Trackers on moving pictures with known motion: at most 0.10 px off for a plane, 0.38 px for a surface, 0.05 px for a cylinder and 0.06 px after a loss.
- Celadon, 1080p, one still with `--gpu`: 0.71 s, and 1.17 s before `finish` could use every processor. Its stills and those of Copper Relay and Fur Detail have the same bytes with 1, 4 and 10 jobs.
- `medialive` and `mediastream` against an add-on that the tests play on a socket of their own: requests byte by byte, good answers, 20 kinds of wrong answers, 25 kinds of wrong records, silence, and nobody there.
- **Not checked with Blender:** no Blender with the stream-plate add-on has answered yet.
- **Not checked by ear or hand:** audible sound in the preview, and mouse and keys in a real window. The tests feed the same events into the window code, and a silent track drove the audio clock.

## Requests

### Rules for new features in `packages/trace` and `packages/world`

The agent a56f535ef0f150d0e owns `packages/gpu` and the GPU files in `native/mac` now. This is how the first version works.

The GPU draws what the CPU tracer drew on 29 December 2026. It leaves a scene to the CPU when it meets anything else. That works as long as a new feature shows in one of these places:

- A material word after the first 12 that is not at the neutral value in `native/mac/surface.h`. The table covers every word of `packages/material`.
- World header words 9, 11, 12 or 13 to 31, or triangle word 19, that are not zero.
- Plan words 11 to 15, 31 or 47 to 63 that are not zero, or a plan that is not `64 + 2 × lights` words long.

A feature that shows in none of them, such as a new meaning for the first 12 material words or for a light record, needs a flag in one of the free plan words. Otherwise the GPU would draw a wrong picture. The firefly limit and the three spreads arrive as numbers, so they may change freely.

### Others

- `ARCHITECTURE.md`: add these to the package table: `viewer`, `viewerfile`, `viewerglb`, `videoin`, `capture`, `capturepng`, `capturescout`, `capturegolden`, `capturepick`, `mediacopy`, `mediavelvet`, `mediaexr`, `mediafile`, `mediafolder`, `mediacache`, `mediamaterial`, `mediaplane`, `mediasurface`, `mediacylinder`, `mediarecovery`, `medialive`, `mediastream`, `capturelayout`, `capturerecord`, `capturelint`, `captureglb`.
- For the agents of `project` and its documents: `mediafolder`, `picture.jpeg`, `picture.profile709` and `encode.piece` are the parts of `project_os_mac.m` and `avwriter_piece_mac.m` that they need.

## Language gaps

- **Objective-C sources.** `input a.m` in a link manifest gives `expected a C source, object, static archive or dynamic library`. A script has to build an archive first.
- **An extern cannot return words.** `extern fn words() -> u64[]` gives `[extern_type] external calls may return u64, i64, an owned string, u8[], Result, Result<u64> or nothing`. The caller makes the array and passes it as `mut`.
- **A Result cannot hold a buffer.** `Result<u64[]>` gives `[result_type] a Result can carry text, a Blob, a number, a bool, an enum or a struct`. A decoder needs one call for the size and one to fill the buffer.
- **C code that uses `vx_ok` or `vx_error`** links only into programs that use results themselves. Otherwise the linker reports `Undefined symbols: "_vx_ok"`. Inputs that every program links have to avoid both.
- **Arguments.** `arg(i)` gives `""` for an empty argument and for one that is missing. `host.args()` counts them.
- **Results of a call** have no fields and no index: `f(x).width` and `f(x)[0]` need a name first.
- **`push` into a row of `vectors`** does not compile. A function with a `mut v: vector` parameter does it.
- **`Blob` in an enum** is not allowed, so an answer that is either bytes or text needs two functions.
- **Packages behind a symbolic link** are not found, so a stage for tests has to copy them.
