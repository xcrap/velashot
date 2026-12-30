# project

From a project file to frames, sound and finished movies, and the command `./velashot project`. The native painter defaults to 64-bit CPU arithmetic. The `--gpu` option enables Metal layer, adjustment, matte and effect kernels. The linear engine also has a [Metal layer stack](linearview.md).

Run the tests with `VELASHOT_TEST_JOBS=2 ./velashot test` and the names in the table. Tests that make their own films need ffmpeg.

## Coverage

### project/render

The five pack*.blood files are in [edit.md](edit.md).

| Upstream file | State | Notes |
| --- | --- | --- |
| container_timing.blood | done | `projectrendertiming` |
| delivery.blood | done | `projectrenderdelivery`: `--max-bytes`, two passes, the sizes and the advice |
| linear_proof, linear_scopes .blood | done | `projectlinearproof` and `projectlinearscopes`, see [linearview.md](linearview.md). `projectrenderlinear` calls them |
| metal_exec.blood | done | `projectrender` for the painter, `projectlinearwrite` for linear movies, see [media.md](media.md) |
| mux.blood | done | `projectrendermux` with ffmpeg. `projectrendersound` mixes the same plan without it, and native movies use that |
| preview.blood, preview_render.blood | done | `projectrenderpreview` |
| preview_cli.blood, preview_cli_files.blood | done | `projectclipreview`, the JSON lines on stdin |
| proof_png.blood | done | `projectrenderproof`, with its colour profile and its own compression |
| render_audio.blood | done | `projectrenderaudio` |
| render_ffmpeg.blood | done | `projectrenderffmpeg`, the engine that needs ffmpeg. It says so when ffmpeg is missing |
| runner.blood | done | `projectrender`, without the search for a wrapper script: here there is one program |
| scopes.blood | done | `projectrenderscopes` |
| container_timing_tests, engine_parity_tests, parity_tests .blood | done | `projectrendertiming`, `projectrenderclock`, `projectrenderffmpeg`, `projectrendermux`, `projectrendervary`, `projectclirender`. The probe cache is tested in `projectmedia` |
| runner_tests.blood | partial | The graph that goes to a file is in `projectrenderaudio`. The wrapper cases have nothing to test |

project/schema/varispeed.blood and scripts/project/varispeed.c, the sound of a speed ramp, are here as `projectrendervary`.

### project/host

| Upstream file | State | Notes |
| --- | --- | --- |
| project_clock.blood | done | `projecthostclock` |
| project_transform.blood | done | `projecthostcurve` |
| project_group.blood | done | `projecthostgroup` |
| project_effect.blood | done | `projecthosteffect` |
| project_generator, project_gradient .blood | done | `projecthostsource` |
| project_glyph.blood | done | `projecthosttitle` draws. `projecttextglyph` measures, see [finish.md](finish.md) |
| project_path.blood | done | `projecthostpath`, without triangles |
| project_particles.blood | done | `projecthostemitter` |
| project_pin, project_surface .blood | done | `projecthostpin` |
| project_comp, project_lut, project_manifest, project_pan, project_player .blood | done | `projecthostplayer` |
| project_capacity.blood | partial | `projecthostplayer.capacity`. `peak_triangles` and `peak_strokes` are left out, because the painter has neither budget |
| project_linear.blood | done | `projecthostlinear` |
| project_linear_preview.blood | done | `projectrenderlinear`, with the counters of the cache |
| project_preview.blood | replaced | The JSONL renderer works directly on stdin. The optional AppKit timeline in `native/mac/project_window.m` drives a persistent instance over pipes |
| project_offcanvas_tests, project_player_tests .blood | done | in `projecthostplayer` and `projectrender`. The stroke canvases have no counterpart |

### project/cli

| Upstream file | State | Notes |
| --- | --- | --- |
| cli_io.blood | done | `projectcliio`. Saving is `projectdocsave` |
| cli_io_tests.blood | done | `projectclirender` |
| cli_media.blood | done | `projectmedia`, `projectmedialoudness`, by the media package |
| cli_planners.blood | done | `projectcliplan`, and `projectcliread` for the manifest |
| cli_render.blood, cli_render_args.blood | done | `projectclirender`, `projectcliargs` |
| dispatch.blood | done | `projectcli`, `projectcliread`, `projectcliargs` |
| help.blood | done | `projectdochelp`, by the edit package |

Upstream has no resumable renders, no job queue and no render lock in these folders. The folder of a project is locked while the project is saved, by the edit package, and the media package keeps decoded files.

## Functions

### A frame

```vela
import projectdoc
import projectrenderscene

fn frame(path: string, at: i64) -> Result<u64> {
    d = vector()
    projectdoc.begin(mut d)
    p = projectrenderscene.load(mut d, path)?
    c = projectrenderscene.canvasOf(d, p)
    projectrenderscene.still(mut d, p, at, mut c)?
    return success(c[0])
}
```

For many frames, open the player once:

```vela
made = projectrenderscene.scene(mut d, p, projectdocscene.Scene(0, p.length, "png", 17, false))?
s = vector()
reel = vector()
banks = vectors(projecthostplayer.BANKS)
player = projecthostplayer.open(mut d, made, p.summary, 0, "", mut s, mut reel, mut banks)?
projecthostplayer.draw(d, s, player, mut reel, banks, 12, mut c)?
projecthostplayer.close(mut reel)
```

### The rest

A program that renders movies begins `main` with `if projectrender.helps() { return }`. The program starts itself again for its workers, and this line is where they work. It covers the linear engine too.

| Function | What it does |
| --- | --- |
| `projectrenderscene.load(mut d, path)`, `checked(mut d, doc, base)` | a checked project: `doc`, `summary`, `length`. Titles that do not fit are refused here |
| `projectrender.How(start, end, quality, kbps, keyframes, proof, flags)` | the range and the settings, 0 or -1 for none. Flags are `AUDIO`, `DRAFT`, `CLEAR`, `HASHES`, `PROGRESS` |
| `projectrender.render(mut d, p, out, codec, how, jobs)` | a movie or a PNG. `Result<u64>`, the receipt as a node |
| `projectrender.renderWith(…, ask)` | the same with another way to reach Blender for live sources |
| `projectrender.preflight(mut d, p)` | opens everything and answers with the capacity |
| `projectrenderffmpeg.render(mut d, p, out, start, end, codec, audio, quality, keyframes, progress)` | the engine `ffmpeg` |
| `projectrenderdelivery.render(mut d, p, out, how, ask, jobs)` | a movie below a size in bytes |
| `projectrendersound.mix(mut d, doc, summary, start, end, cache, mut out)` | the mix of a range as samples |
| `projectrendermux.mix(mut d, doc, summary, start, end, folder)` | the mix through ffmpeg, which `loudness` measures |
| `projectrenderpreview.scaled(mut d, p, frame, width, height, crop, clear, mut raw)` | a frame or a part of one as BGRA of 8 bits |
| `projectrenderpreview.measure(mut d, p, frame, options)` | the scopes of a frame |
| `projectrenderscopes.analyze(mut d, raw, width, height, options)` | the scopes of any BGRA picture |
| `projectrenderlinear.frameInto`, `scopes`, `show`, `preflight` | the same for the linear engine |
| `projecthostlinear.scene`, `open`, `drawBy(jobs, …)`, `close` | the linear stack, rounded once to HALF |
| `projectrenderproof.sheet(plates, w, h, count)` | the proof PNG |
| `projectcli.run(args)` | the command. Returns the exit status |
| `projectcli.reply(args, mut said)` | the same, and gives the line instead of printing it |

The exit status is 0, or 2 with `{"ok":false,"code":…,"field":…,"message":…}` on stdout.

## Speed

Frames of 1920 x 1080 on a Mac with 14 cores that was busy with other builds (load 30). The film `reel` has a dissolve between two H.264 clips, a glowing title, a small title, a gradient bar and sound.

| Work | Milliseconds per frame |
| --- | --- |
| one process, one clip that fills the frame | 35 to 47 |
| one process, dissolve, titles and glow | 65 to 104 |
| the movie `reel` as H.264, 10 processes | 21 to 28 |
| a linear ProRes from a graded 10-bit HEVC camera, 10 processes, load 40 | 44 to 58 |
| the same with an optical glow, load 40 | 45 to 83 |
| a preview request at full size, load 60 | 140 to 530 |
| a preview request of the linear engine with glow, load 60 | 520 to 840 |

`reel.mp4` is H.264 High, 1920 x 1080, yuv420p, BT.709, 90 frames in 3.0 s with AAC at 48 kHz, as ffprobe reads it. Three of upstream's samples (`groups`, `text`, `comp-motion`) were rendered to movies as well.

## Project changes through Bloodshot 3ee755a

- `preview --window` supports seeks, playback, clip grading, particle edits, undo and saving a new file. `--window-shot PNG` renders the same window offscreen. See the [editing guide](../guide/editing.md).
- `turbulent_displace.ramp` adds six scalar fields to the packed effect. Omitting it keeps the original nine arguments. Both CPU and Metal evaluate the strength at pixel centers.
- The video probe keeps color primaries and transfer tags. Ordinary BT.709 exports reject unsupported transfers on visible clips and their child compositions. FFmpeg converts supported non-BT.709 SDR tags.
- Automatic engine selection can promote 32 or more visible cuts to the native compositor within its 32-file limit. Inputs needing SDR primary or transfer conversion remain on FFmpeg in this path.
- WebM VP8 and VP9 alpha metadata selects the appropriate libvpx decoder during FFmpeg rendering and proxy creation. The SDR conversion path preserves alpha with a separate mask and handles odd fitted widths by padding and cropping color planes.
- With at least 16 active FFmpeg inputs, each decoder and the filter graph run with one thread. This limits the number of threads when many clips overlap or a project contains many cuts.
- FFmpeg sound seeks now anchor non-48 kHz media at the clip in-point on a common sample and microsecond boundary. A fade affects the seek of its own clip.
- QuickTime PNG samples use ImageIO and retain straight alpha at 8 or 16 bits. The reader checks dimensions, complete image data and critical chunk CRCs before decoding.

## Clip gain automation from Bloodshot ebdbfdc

`projectmediagain` samples [clip volume curves](../guide/editing.md#automate-clip-volume) at the project's 48 kHz sample positions. Continuous cuts share the same source decode and tempo filter. Each clip keeps its own key origin. The native mix evaluates the curve directly. FFmpeg renders, EXR sound, muxing and loudness use mono float32 envelopes in private staging folders. The mixer streams them in blocks of at most 64 KiB and limits each mix to 64 varying spans and 57,600,000 temporary envelope bytes.

`./velashot test projectmediagain` checks both render paths, gain limits, easing, fractional rates, split clips, ducking and loudness edits.

## Differences

### Pictures

Upstream approved pictures for 13 of its samples. All of ours were compared with them, 129,600 pixels each. The numbers are pixels that are off by more than 16 of 255, by more than 64, and the largest difference.

| Sample | > 16 | > 64 | Largest | Cause |
| --- | --- | --- | --- | --- |
| comp-motion, dark-gradient, grain | 0 | 0 | 13, 2, 3 | rounding |
| blur, glow, fast-motion, groups, images | 7 to 34 | 0 | 58 | edges: exact coverage here, a ramp there |
| masks | 166 | 153 | 84 | the edge of a mask |
| paths | 171 | 2 | 70 | curves are not cut into triangles here |
| strokes | 296 | 26 | 77 | upstream fades a stroke over 0.75 pixels |
| text | 1,234 | 233 | 129 | upstream lets Core Graphics move small letters up or down to whole pixels |
| text-scaled | 2,585 | 2,476 | 224 | the same, on enlarged letters. With that shift taken out, 41 and 0 remain, at most 42 |

- Joined letters have no seams, and the place where a long title gets its `…` is searched here.
- A crop at a fraction of a pixel is rounded to whole pixels.
- A frame in which nothing moves is drawn once instead of once for each tap of the shutter.
- Previews are made smaller by an average over the area, weighted by alpha. Upstream uses vImage.
- There are no limits on triangles and strokes, so messages about them do not exist.

### Sound

- Native movies get their sound from our own mixer and need no second step.
- Sound at another speed that keeps its pitch is stretched here by overlapping pieces, and through ffmpeg by `atempo`, as upstream.
- The timestamps of a ramped sound are read with `framecrc`, not from a log.

### Movies

- Hardware H.264 and HEVC differ in the last bits from run to run. The painted pictures, `--frame-hashes` and ProRes do not, sound included. Only sound from an HE-AAC version 2 source can still vary, by about 5e-5.
- `--engine metal` names the painter, so that scripts and receipts keep working. `auto` uses it too when there is no ffmpeg.
- An export that fails, or that is refused because the file exists, leaves neither a file nor a staged one, and the old movie stays.
- ffmpeg's progress is read after it ends. There is no time limit on it, and an error quotes the end of its log.

### The command

- `still`, `render` and `preview` check that titles fit before they start.
- `follow`, `svg` and `clone` check their options before they read the project.
- Help says `velashot`, and the profile in a proof is called "Velashot Rec.709".
- `elapsed_ms` of a preview is in whole milliseconds. A piece of a preview is a normal MP4. An edit opens the scene again.
- The message about a missing font does not name the substitute.
- A LUT is found by its real path, so there is no message that it changed during the render.
- A number that upstream keeps in 32 bits shows its digits as a double: `0.10000000149011612` for 0.1.

### The linear engine

- A camera is read with `videoin.readScene`, in floats of 32 bits, and rounded to HALF. Light below black and above white is kept, as upstream.
- Its rules for cameras use what the probe found and starts in nanoseconds, so a start may be off by 1 ns.
- Live Blender sources also work in `still`, `render`, `scopes` and `validate`. Upstream answers `not_implemented`. A scene that changed is opened again for every frame.
- `cache_stats` counts our own shelf of four plates, and `resident_bytes` counts plates of 64-bit floats.
- `--proof-bg` is repeated in the receipt and has no effect, as upstream.
- "restart linear preview…" and "exceeds the resident canvas" cannot happen.

## Requests

- **`host`:** a write to stdout without a line feed, for raw replies.

## Language gaps

```vela
v = vector()
v = vector()                     // [buffer_rebind] use a fresh name for a vector
for x in [1000, W * 2 - 1] { }   // [invalid_loop] Expected an array name or a start..end range
k = [0.2, 0.4]                   // [type_mismatch] expected u64, found f64
```

The first asks for `clear(mut v)`, which the message could say. The second accepts plain numbers and constants, but no arithmetic.

An error is one text. The command needs a code, a field, a message and a hint, so `projectdoc.trouble` packs them into a line and `projectdoc.problem` takes them apart again.
