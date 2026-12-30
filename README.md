# Velashot

Velashot makes films from code. A film is a program that turns a time into a picture. The same program renders stills, writes the movie with its sound and checks every frame.

It is a port of [Bloodshot](https://github.com/anomalyco/bloodshot) (MIT, © 2026 Anomaly), a film studio written in the Blood language. Here the films and the studio are written in [Vela](https://github.com/xcrap/vela). A thin layer in C, Objective-C and Metal calls Apple's frameworks.

**New here?** This page shows the main things once. The [guides](docs/guide/README.md) go step by step: [set it up](docs/guide/setup.md), [make a film](docs/guide/films.md), [cut movies together](docs/guide/editing.md), [animate a character](docs/guide/performance.md).

**Working with a coding agent?** [skills/velashot](skills/velashot/SKILL.md) teaches it to write and check films, with a short reference for each craft and 17 example films.

## Install or build

The [macOS installer](docs/guide/install.md) accepts signed releases from a local folder or an HTTPS feed. It includes the pinned compiler and supports daily background updates, manual updates and rollback. You need a feed and its trusted public key. The release guide also covers building your own feed.

For a source checkout, use the following tools.

- A Mac with Apple Silicon. The 2D renderer can use Metal without ray tracing. The 3D tracer needs a GPU that supports ray tracing to run with `--gpu`.
- Xcode or its command line tools, for `clang`.
- The Vela compiler, version 0.8.0-dev at commit `b79c94c` on `dev/0.8`, in a folder named `vela` beside this one. Follow the [setup steps](docs/guide/setup.md#what-you-need) to get that version and its submodules. `VELA=/path/to/vela` names another place. Vela builds itself the first time and needs Rust for that.
- `ffmpeg` and `ffprobe` for `velashot project`, for tools that read movies, and for GIF, WebM and AV1. Films render to H.264, HEVC and ProRes without them.
- `python3` for the tests. It comes with the command line tools.
- Node.js 20 or newer for `performance verify` and the full test suite. The [motion player](docs/guide/performance.md#watch-and-check-a-take) works offline with the bundled Three.js runtime.
- Blender is optional. Velashot can use the denoiser that comes with it, and a project can show pictures from a scene that is open in it.

## Render a film

```sh
mkdir -p target
./velashot list
./velashot frame copper_relay f92 target/contact.png
./velashot render copper_relay target/copper_relay.mp4
```

Use `--layout-size` for one pixel per layout point. For example, `./velashot run copper_relay --still target/one.png --at f92 --layout-size --gpu` makes a 960 × 540 preview. An explicit `--size` takes precedence. Boolean controls accept `--set NAME=1` and `--set NAME=0` as well as `true` and `false`.

The first command that needs a film builds it, which takes a few seconds. `f92` is a frame. `1.5s` and `300ms` are times. Run the commands in this folder, because films look for `fonts/` there.

| Film | What it shows |
| --- | --- |
| [copper_relay.vel](copper_relay.vel) | 2.5 s of 2D motion. One contact drives a lamp and the sound. The best one to read first. |
| [celadon.vel](celadon.vel) | 2 s of path-traced 3D without sound. A camera rises over a glazed cup. |
| [fur_detail.vel](fur_detail.vel) | 1 s, a test picture of 12,288 hairs on a ball. Made for `--size 320x240`. |
| [release_day.vel](release_day.vel) | 7 s made from ready parts: a code window, a terminal, a dialog and a chart. `verify` runs the layout checks on it. |
| [write_it_plain.vel](write_it_plain.vel) | 40 s about the Vela language, with sound. An original film, like the one above. The first three are ports. |

## Direct a take and adjust a simulation

```sh
./velashot project preview assets/preview-sparks.json --window --at @look --gpu
./velashot run firelight --preview --gpu
./velashot performance live --movie rehearsal.mov --seconds 20 -o target/rehearsal
./velashot upstream
```

Use the [Mac project window](docs/guide/editing.md) to play, scrub and edit the example, or change the heat, wind and lens in [Firelight](firelight.vel). Supply your own movie for [performance capture](docs/guide/performance.md), or omit `--movie rehearsal.mov` for the camera on macOS 14 or newer. The [upstream guide](docs/port/refresh.md) explains automatic tracking, how to compare both renderers and what still differs.

## Look at it and check it

| Command | What it does |
| --- | --- |
| `./velashot view` | Opens all films, and pictures, movies and 3D files, in one window |
| `./velashot run copper_relay --preview` | A window to play, scrub and change one film |
| `./velashot strip copper_relay target/strip.png` | A contact sheet |
| `./velashot params celadon` | Lists what `--set` can change |
| `./velashot frame celadon f57 target/wide.png --size 640x360 --spp 16 --set key_width=4.8` | One frame with a change |
| `./velashot frames target/copper_relay.mp4 --around f92 --out target/around.png` | Frames out of a finished movie |
| `./velashot verify copper_relay` | Checks every frame, then the sound |
| `./velashot scout celadon` | Where the subject is and how fast it moves |
| `./velashot viewer open celadon` | Steers the window of `view` from a script or another terminal |

- `verify` finds broken pixels, one-frame pops and sound that clips. In films that draw with `packages/stage` it also finds text that is cut off, overlaps or is hard to read. Of the films here, only `release_day` does. It ends with status 1 when it finds something.
- `scout` needs a film that marks its subject with `film.subject`. Of these films, only Celadon does.
- A 3D picture at rest gets finer step by step in `--preview` and `view`. It stops when you go to another frame or change something.
- `--preview-shot FILE.png` in place of `--preview` saves a picture of the window without opening it.
- `viewer` can also play, jump, set parameters, take a picture and tell what is selected. It answers in JSON.
- `render` runs the same checks first, without the pictures, and stops when they find something. `--no-verify` renders anyway.
- `./velashot help` groups all commands by task, and `./velashot help COMMAND` explains one. `./velashot run FILM --help` lists the flags of a film.

## Render a heavy film

```sh
./velashot frame copper_relay f92 target/contact-gpu.png --gpu
./velashot frame celadon f57 target/gpu.png --gpu
BLOODSHOT_DENOISE=oidn ./velashot frame celadon f57 target/clean.png --size 640x360 --spp 16
./velashot render copper_relay target/copper_relay.mp4 --timeout 600
./velashot farm --binary .build/copper_relay --frames 0..149 --worker local \
  --out target/frames --mux target/farm.mp4 --fps 60
```

- Films draw on the CPU by default. With `--gpu`, Metal can paint shapes and text, combine layers, apply effects and stamps, mix shutter samples for motion blur and give the frame its film look. If a GPU pass fails while drawing a 2D still or movie, the worker redraws the whole frame on the CPU before writing it.
- The same flag turns on [3D path tracing](docs/port/gpuwide.md) and [simulations](docs/port/gpusolve.md) on the GPU, including liquids, impacts, fires, plumes, steam, rivers, particle sprites, [sand, snow, mud and jelly](docs/port/gpumpm.md). Wide scenes also use Metal for caustics, denoising, light shafts, probes, light sampling and the lighting analysis of a pick.
- `BLOODSHOT_DENOISE=oidn` cleans 3D pictures with Intel's denoiser, which comes with Blender. It was better than our own in every scene that we measured, see [oidn.md](docs/port/oidn.md).
- `--timeout` ends a render that takes longer than so many seconds.
- `--aov-dir DIR` writes layers of 3D frames as EXR files for compositing: color, depth, normals, mattes and light groups. `--aov albedo,depth` picks some.
- `BLOODSHOT_SPP`, `BLOODSHOT_BOUNCES` and `BLOODSHOT_ADAPTIVE_ERROR` change the quality of 3D scenes from outside the film. [native.md](docs/port/native.md) lists all of these settings.
- `farm` shares the frames between Macs over SSH. Add `--worker USER@HOST` for each other Mac. The movie has no sound, unless `--audio` names a WAV file. [farm.md](docs/port/farm.md) says what the other Macs need.

## Write a film

Save this as `hello.vel` in this folder:

```vela
// Hello. A card slides in and stops.
import canvas
import clock
import color
import draw
import film
import font

fn controls(mut knobs: dict, mut notes: stringVector) {
    film.control(mut knobs, mut notes, "reach", 300.0, 0.0, 600.0, "How far the card goes, in points")
}

fn assets() -> u8[] { return font.system() }

fn setup(knobs: dict, face: u8[]) -> u64[] {
    rig = array(1)
    rig[0] = floatBits(film.knob(knobs, "reach"))
    return move rig
}

fn paint(rig: u64[], face: u8[], shot: film.Shot, mut c: u64[]) {
    u = clock.ramp(shot.ns, 0, clock.ms(1000))
    x = 80.0 + fromBits(rig[0]) * u * (2.0 - u)
    canvas.fill(mut c, color.srgb(16, 18, 21))
    draw.panel(mut c, x, 220.0, 200.0, 100.0, 20.0, color.srgb(255, 151, 76), 1.0)
    font.write(mut c, face, "Hello", x + 55.0, 250.0, 34.0, color.srgb(16, 18, 21), 1.0)
}

fn finish(rig: u64[], mut c: u64[]) {}

fn sound(knobs: dict) -> u64[] { return array(0) }

fn main() {
    film.run("Hello", clock.ms(1500), 60, 4, controls, assets, setup, paint, finish, sound)
}
```

```sh
./velashot check hello
./velashot frame hello 500ms target/hello.png --set reach=500
./velashot render hello target/hello.mp4
```

`setup` runs once and returns numbers that every frame reads. `paint` draws the picture at `shot.ns` on a stage of 960 by 540 points, whatever the size of the movie. `finish` grades the frame, and `sound` returns the mix, or nothing as here. The `4` is the number of moments mixed into each frame for motion blur.

`reach` is a number. A parameter can also be a whole number, a time, a switch, a color, a text, a choice or a point. `film.tint(mut knobs, mut notes, "card", "#ff974c", "Color of the card")` in `controls` declares a color, `film.ink(knobs, "card")` reads it in `setup`, and `--set card=#4c9cff` changes it.

To find a function, search for it with `./velashot catalog soft shadow` or `./velashot catalog draw.panel`. The answer has the signature, the comment above it and an example.

`./velashot shot spring 300 --duration 0.8` says when a spring over 300 pixels stands still. `shot` also has numbers for cues, lenses and the time that a long render takes.

[ARCHITECTURE.md](ARCHITECTURE.md) explains how the packages fit together and how pictures, meshes and sound lie in memory.

## Edit with `velashot project`

A project is a JSON file with clips on tracks. This joins the two movies from above. It needs `ffmpeg`.

```sh
./velashot project init target/copper_relay.mp4 target/hello.mp4 --rate 60 -o target/cut.json
```

Save the edits as `target/title.json`. They shorten the first clip, mark the cut and add a title:

```json
[
  {"op": "trim", "id": "clip1", "start": 0, "end": 120, "ripple": true},
  {"op": "marker", "name": "cut", "clip": "clip2", "edge": "start", "offset": 0},
  {"op": "generate", "id": "words", "source": {"type": "text", "text": "One cut", "size": 96, "font": "../fonts/Anton.ttf"}},
  {"op": "add", "clip": {"id": "title", "src": "words", "track": 1, "at": 0, "in": 0, "duration": 120, "rect": [160, 90, 1600, 160]}}
]
```

```sh
./velashot project apply target/cut.json --ops target/title.json -o target/titled.json
./velashot project still target/titled.json --at f60 -o target/title.png
./velashot review target/titled.json --around @cut --span 6 --out target/around-the-cut.png
./velashot project render target/titled.json -o target/titled.mp4
```

Every answer is one line of JSON. No command changes a source movie. `./velashot project --help` lists the other commands, such as captions, stabilizing, matching two shots and removing an object. `./velashot project schema --section ops --pretty` shows an example of every edit. For EXR frames, `--engine linear` works in linear light and writes EXR or ProRes.

## What is ported

Bloodshot has about 293,000 lines of Blood outside its tests. Most of that has a counterpart here. Each report lists the original files one by one as done, partial or not started, and says where results differ.

| Area | Report |
| --- | --- |
| Time, easing, springs, color, noise | [motion](docs/port/motion.md), [fields](docs/port/fields.md) |
| Shapes, SVG, layers, masks, effects, transitions | [vector2d](docs/port/vector2d.md) |
| Fonts, type styles, animated text, captions | [text](docs/port/text.md) |
| The 2D stage, its camera, interface parts, automatic layout | [stage](docs/port/stage.md) |
| Film looks, lenses, grain, stamps | [look](docs/port/look.md) |
| 2D drawing, effects, motion blur and film looks on the GPU | [gpu2d](docs/port/gpu2d.md) |
| Modeling, sculpting, textures, skies, materials, OBJ and glTF | [mesh](docs/port/mesh.md), [surface](docs/port/surface.md) |
| Path tracing on the CPU and the GPU, Intel's denoiser | [tracer](docs/port/tracer.md), [gpuwide](docs/port/gpuwide.md), [oidn](docs/port/oidn.md) |
| Rigid bodies, breaking, cloth, soft bodies, rods | [bodies](docs/port/bodies.md), [cloth](docs/port/cloth.md) |
| Seas, liquids, particles, smoke, fire, trees, sand, snow | [fluids](docs/port/fluids.md), [matter](docs/port/matter.md), [gpusolve](docs/port/gpusolve.md) |
| Rigs, walking, skinning | [character](docs/port/character.md) |
| Instruments, voices, effects, mixing, loudness | [audio](docs/port/audio.md) |
| Checks for layout, pictures, sound and 3D scenes | [verify](docs/port/verify.md) |
| Movie formats, EXR, windows, the bridge to macOS | [native](docs/port/native.md) |
| Projects: timeline, media, titles, tracking, cleanup | [edit](docs/port/edit.md), [media](docs/port/media.md), [finish](docs/port/finish.md), [project](docs/port/project.md) |
| Projects in linear light: glow, scopes, preview | [linearview](docs/port/linearview.md) |
| Command-line tools, steering the viewer, motion capture | [commands](docs/port/commands.md) |
| Rendering on several Macs | [farm](docs/port/farm.md) |

## Motion capture

Add `--viewer` to `performance mocap` or `performance compile`, then open the output folder’s `index.html`. The [performance guide](docs/guide/performance.md) includes sample inputs, playback controls and live direction with `performance studio`. Run `./velashot performance verify DIR` to check the exported GLBs and sample their animation.

## Remaining limits

[COVERAGE.md](docs/COVERAGE.md) has the whole list. The main gaps:

- The CPU handles short titles and complex shaping. [Long text runs](docs/port/gputext.md) can use Metal for character mapping, advances and kerning. Path edges, hair mesh generation, custom pixel callbacks and full-precision linear project compositing also use the CPU. Project previews support `--engine linear --gpu` for display conversion.
- Velashot targets Apple Silicon Macs. Linux and Windows hosts, Bloodshot’s release channels and its language-specific tools are outside this port.

These parts have tests, but have never been used for real:

- **The farm.** It ran with workers on one Mac and with a stand-in for SSH, never between two Macs.
- **Blender with a window.** Live pictures work with a real Blender that runs in the background. Nobody has tried them with one that is open on the screen.
- **Godot.** `velashot performance godot-check` has only met scripts that play Godot.
- **Sound.** It is measured for loudness, spectrum and clicks. Nobody has listened to it.
- **The windows.** Tests feed them events and compare pictures of them. Nobody has worked with `--preview` or `view` by hand.

## Compare with Bloodshot

[Paired renders](docs/port/refresh.md) cover Copper Relay frames 86–92 and Celadon frames 55–59 at 1080p. The report shows a movable divider, per-frame differences, median elapsed time and peak process memory. To check for speed and memory regressions against a local build, run

```sh
./velashot compare --bloodshot /path/to/bloodshot/target --repeat 3 --min-speedup 1 --max-rss-ratio 1 --max-mae 1 --max-temporal 1
```

## Tests

```sh
./velashot test clock published
```

Without names it runs all tests, which takes long: there are hundreds. Each test is a small program that gets built first. Six run at the same time, and `VELASHOT_TEST_JOBS=2` makes it two.

Two [Mac runs](docs/port/gpu2d.md#mac-validation) each passed 22 selected tests. All 12 CPU frames matched `main` byte for byte. Of four 1080p frames drawn on both processors, three matched exactly. In Copper Relay, 53 of 6,220,800 color values differed by 1 out of 255.

[docs/PORT.md](docs/PORT.md) has the rules of the port, and [docs/LANGUAGE_GAPS.md](docs/LANGUAGE_GAPS.md) what Vela lacked for it.

## License

Velashot is available under the [MIT License](LICENSE). The original Bloodshot and Blood notices are in [LICENSE.bloodshot](LICENSE.bloodshot) and [LICENSE.blood](LICENSE.blood). The fonts in `fonts/` are under the SIL Open Font License, with the notices beside them. [LICENSE.third-party.md](LICENSE.third-party.md) covers other work that came with Bloodshot, such as a table for the sheen of cloth under the Apache License 2.0.
