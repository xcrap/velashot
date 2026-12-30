# Editing

[Look inside a movie](#look-inside-a-movie) · [Make a cut](#make-a-cut) · [Look at the cut](#look-at-the-cut) · [Automate clip volume](#automate-clip-volume) · [Render and send it](#render-and-send-it) · [Work from a program](#work-from-a-program) · [More edits](#more-edits) · [Live pictures from Blender](#live-pictures-from-blender) · [Limits](#limits)

`./velashot project` edits movies, sound, titles and drawings on a timeline. A project is a JSON file. No command changes a source movie. All of this needs `ffmpeg` and `ffprobe`.

Render the two shots that this guide cuts together, and the sound of the first as a file:

```sh
./velashot render copper_relay target/copper_relay.mp4
./velashot run copper_relay --audio-out target/relay.wav
./velashot run celadon --render target/celadon.mp4 --size 960x540 --spp 8 --gpu
```

## Look inside a movie

```sh
./velashot project probe target/copper_relay.mp4
./velashot sheet --in target/copper_relay.mp4 --count 8 --tile-w 320 --labels --out target/sheet.png
./velashot frames target/copper_relay.mp4 --at f90 --out target/frame90.png
./velashot review target/copper_relay.mp4 --around f90 --out target/around.png --json
./velashot project landmarks target/copper_relay.mp4 --rate 60 --from 0 --to 2s
```

- `probe` gives the size, rate, length and codecs.
- `sheet` puts frames of a movie side by side. `--frames 0,90,120` picks them by number.
- `frames` writes one frame of a movie at full size. With several numbers, or with `--around f90`, it makes a sheet with the time and the loudest sample of each. It needs no ffmpeg.
- `review` shows the frames around a moment, with the sound peak of each one. It also takes a project.
- `landmarks` finds the hits, silences and tempo of the sound. Here it reports hits at frames 30 and 90.

## Make a cut

Start a project with the two movies, one after the other:

```sh
./velashot project init target/copper_relay.mp4 target/celadon.mp4 --rate 60 --size 1920x1080 -o target/edit.json
```

The clips are called `clip1` and `clip2`, and lie on track 0. Save these edits as `target/ops.json`:

```json
[
  {"op": "trim", "id": "clip1", "start": 30, "end": 120, "ripple": true},
  {"op": "trim", "id": "clip2", "start": 100, "end": 190, "ripple": true},
  {"op": "media", "id": "mix", "path": "relay.wav"},
  {"op": "add", "clip": {"id": "sound", "src": "mix", "at": 0, "in": 30, "duration": 120, "track": 5, "video": false, "fade_out": 30}},
  {"op": "set", "id": "clip1", "fields": {"audio": false}},
  {"op": "set", "id": "clip2", "fields": {"audio": false}},
  {"op": "transition", "left": "clip1", "right": "clip2", "before": 6, "after": 6},
  {"op": "generate", "id": "title", "source": {"type": "text", "text": "Contact", "size": 96}},
  {"op": "add", "clip": {"id": "name", "src": "title", "at": 6, "in": 0, "duration": 48, "track": 3, "transform": {"ty": -240}}},
  {"op": "marker", "name": "hit", "clip": "clip1", "edge": "start", "offset": 60}
]
```

```sh
./velashot project apply target/edit.json --ops target/ops.json --with-undo -o target/cut.json
```

What to know about them:

- **They run in order,** and each one sees the result of the one before. If one fails, nothing is written, and the message names it, such as `ops[2]`.
- **Numbers are frames of the timeline.** `trim` takes the new start and end there. With `ripple`, everything after it on the track moves up.
- **Paths are relative to the project file.**
- **Higher tracks cover lower ones,** and a track holds one clip at a time. Sound from all tracks adds up.
- **A dissolve needs spare frames.** That is why `clip2` first loses some frames at its head. It also needs two different source files. Their sound has to match too. Celadon is silent, so both clips are muted here, and the sound lies on a track of its own.
- **A marker that names a clip** moves with it.

`-o` writes a new project. Without it, `apply` changes the file in place. `--dry-run` only checks. The answer contains the whole new project, and with `--with-undo` a list of edits that takes the change back.

## Look at the cut

```sh
./velashot project inspect target/cut.json --at f42
./velashot project still target/cut.json --at @hit -o target/hit.png
./velashot project still target/cut.json --at 90 -o target/dissolve.png
./velashot project measure target/cut.json
./velashot project scopes target/cut.json --at f42
./velashot project diff target/edit.json target/cut.json --compact
./velashot review target/cut.json --around @hit --span 6 --out target/around-hit.png
```

- A time is `f42`, `42`, `1.5s`, `250ms`, `HH:MM:SS:FF` or a marker as `@hit`.
- `inspect` says which clips are visible, which source frame each shows and where its corners are.
- `measure` gives the size of each title before anything is drawn, and how far it runs out of its box.
- `scopes` measures brightness, color and clipping, also for a part of the frame with `--roi X Y W H`.
- `diff` names the changed clips and the frames that need a new look.

## Automate clip volume

Set `gain_db` to a number between −120 and 36 or give it a list of keyframes. This edit lowers the sound by 12 dB from frame 18 to frame 30, holds it there through frame 60 and brings it back by frame 72. Frame zero is the first frame of the clip.

```json
[
  {"op": "set", "id": "sound", "fields": {"gain_db": [
    {"at": 18, "value": 0, "ease": "smooth"},
    {"at": 30, "value": -12, "ease": "hold"},
    {"at": 60, "value": -12, "ease": "smooth"},
    {"at": 72, "value": 0}
  ]}}
]
```

The mixer interpolates in dB at 48,000 samples per second. It applies the curve after speed changes and before fades. Each key sets the easing toward the next one. Choose `linear` (the default), `hold`, `smooth` or `bezier` with four control values. Outside the keys the nearest value holds.

To duck a sound under narration, measure the voice at the project frame rate. With both clips starting together at 60 fps, run

```sh
./velashot project audio-keys target/voice.wav --rate 60 --range 0 -18 --tag-range
```

Use the returned `keys` array as `gain_db` on the **background** clip. An active voice lowers the background by up to 18 dB. The first key's `audio_range` tag lets `scale_values` adjust the depth around the quiet level. `loudness --emit-ops` shifts every key by the same amount and keeps the tag.

Each render or loudness window allows up to 64 varying gain curves and 300 seconds of varying audio in total, counting overlapping clips separately. Constant sections in a window need no envelope file. See `./velashot project schema --section audio_gain` for the details.

## Render and send it

```sh
./velashot project validate target/cut.json --preflight
./velashot project loudness target/cut.json --target -16 --ceiling -1
./velashot project render target/cut.json -o target/cut.mp4
./velashot project render target/cut.json --codec hevc --max-bytes 400000 --audio-kbps 96 -o target/message.mp4
./velashot project package target/cut.json -o target/sent
./velashot project verify-package target/sent
```

- `validate` checks the file. `--preflight` also opens every source and font.
- `loudness` measures the mix and proposes a safe change. With `--emit-ops` it prints that change as edits for `apply`.
- `--max-bytes` picks the bit rate so that the file fits, and encodes twice.
- `package` copies the project and everything it uses into one folder with checksums. `verify-package` checks a folder that somebody sent you.

An output that exists is refused. Add `--replace` to overwrite it.

The native painter appears as `metal` in receipts. It uses the CPU by default. Add `--gpu` to `preview`, `still` or `render` to send supported layers, adjustment blends, mattes and effects to Metal. Small pictures and unsupported operations still run on the CPU. The default engine for a plain cut is usually FFmpeg. Forcing `--gpu` selects the native painter for ordinary projects and works with `--engine linear` too.

For BT.709 exports, convert or tone-map HDR and log sources before use. A visible clip with an unsupported transfer function stops the export. FFmpeg converts supported SDR transfers and primaries after normalizing the matrix and range. The native reader also accepts 8-bit and 16-bit PNG video in QuickTime, including straight alpha.

`--engine linear` works in linear light, keeps light above white, and writes EXR frames or ProRes. Its movies have to be 10-bit HEVC, as a camera or the preset `master-10bit` writes them:

```sh
./velashot run copper_relay --render target/deep.mp4 --preset master-10bit --to f30
./velashot project init target/deep.mp4 --rate 60 --size 1920x1080 -o target/deep.json
./velashot project render target/deep.json --engine linear --codec exr --from f20 --to f22 --no-audio -o target/frames
./velashot project render target/deep.json --engine linear -o target/linear.mov
```

For plain cuts with transparent WebM clips, use `--engine ffmpeg` or leave the engine on automatic. The decoder needs FFmpeg with libvpx support. Velashot reads the VP8 or VP9 alpha flag even when the reported pixel format is opaque, and keeps that alpha plane while converting SDR colors. A WebM clip requiring effects still needs conversion to a format the native player can open, such as a ProRes 4444 movie.

## Scrub and edit on a Mac

Start with the included editable spark fountain. The second command saves a PNG of the same window without opening a visible window.

```sh
./velashot project preview assets/preview-sparks.json --window --at @look --gpu
./velashot project preview assets/preview-sparks.json --window-shot target/sparks.png --at f36 --gpu
```

- Click a clip to select it. Drag the orange playhead or click the ruler to seek. Scroll to other tracks or use the inspector menu.
- Press Space to loop the picture at the project rate. Use the arrow keys to step, Home for the start and End for the last frame. Playback is silent. When rendering falls behind, the clock keeps moving and the window shows the latest available picture.
- Adjust opacity, exposure, temperature, saturation and contrast. Changes apply when you release a slider. Linear projects expose opacity and exposure. Keyframed controls stay locked.
- Select a particle clip to change its emission rate, lifetime, speed, spread, drag and size. Every clip that uses that source reflects the change.
- Undo with ⌘Z. Use **Save Copy** or ⌘S to write a new project file. The original stays untouched. Closing the window discards unsaved changes.
- The blue-green line on the ruler shows cached pictures. The window preloads up to 240 frames within a 256 MiB budget for decoded pixels. Edits invalidate the cache. Use **Refresh** after changing media on disk.

Use `--at` with a frame, marker or project timecode. The window accepts the same `--transparent`, `--proof-bg` and `--engine linear` options as the JSONL preview.

A turbulent displacement can vary in strength from one side of the image to the other. The following effect keeps the top of a picture still and builds to full displacement near its bottom.

```json
{"type":"turbulent_displace","dx":15,"dy":5,"ramp":{"axis":"y","start":50,"end":380,"start_strength":0,"end_strength":1,"smooth":true}}
```

Set `axis` to `x` for a horizontal ramp. Endpoints are in pixels, and strengths range from 0 to 1. Reversing the endpoints reverses the ramp. Omit `smooth` for linear interpolation. Both endpoints and strengths are constant numbers.

## Work from a program

Every answer is one line of JSON with `ok`. A failure has `code`, `field` and `message`, and status 2.

`preview` stays open and reads a line of JSON for every picture or change. Save this as `target/lines.jsonl`:

```jsonl
{"at": 42}
{"at": 42, "ops": [{"op": "patch", "id": "name", "props": {"transform.ty": -120}}]}
{"save": "target/moved.json"}
```

```sh
./velashot project preview target/cut.json < target/lines.jsonl
```

Each answer names the file with the picture and the `revision` of the project. Send that as `base` with the next `ops` to be sure that nobody else changed it. `undo` in the answer holds the edits that go back.

Send `{"reload": true}` to read the original project again without restarting the preview. Include `base` to require a specific session revision. If the session has unsaved edits, the reply is `unsaved_changes`. Save a copy first or explicitly discard those edits with `{"reload": true, "force": true}`. A malformed project on disk leaves the open project intact.

## More edits

Two commands show the format of everything. The first lists the topics, the second shows an example of each edit:

```sh
./velashot project schema --index
./velashot project schema --section ops --pretty
```

| To do this | Look at |
| --- | --- |
| Split, roll, slip and slide clips | `--section ops` |
| Animate a value with keys | `--section key_edit`, `key_timing` |
| Slow down, speed up, reverse or freeze | `--section retime`, `ramp` |
| Fade and shift sound | `--section audio_fades`, `audio_offset_samples` |
| Subtitles from an SRT file | `project captions`, `--section captions` |
| Fit a title into a box or along a path | `project fit-text`, `--section fit_text`, `text_path` |
| Steady a shot | `project stabilize`, `--section stabilize` |
| Match the light of two shots | `project match`, `--section match` |
| Change one color only | `project qualify`, `--section qualify` |
| Remove an object | `project clone`, `--section clone` |
| Keep a person in front of a title | `project occlude` and `holdout`, `--section matte` |
| Zoom in on something that moves | `project follow`, `--section follow` |

Commands that plan an edit, such as `captions` and `stabilize`, only print it. Add `--emit-ops` and give the result to `apply --ops -`.

## Live pictures from Blender

A project can show a Blender scene without a render in between. This part needs Blender. Any `.blend` file will do. The one from our tests has an orange square that moves to the right:

```sh
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python tests/blender/scene.py -- make "$PWD/target/set.blend"
```

Save this as `target/set.json`. `session` is a name of your choice:

```json
{
  "version": 1, "rate": "24", "size": [960, 540],
  "media": {"back": {"type": "stream_plate", "blend": "set.blend", "session": "set", "frames": 24}},
  "clips": [{"id": "one", "src": "back", "at": 0, "in": 0, "duration": 24, "track": 0}]
}
```

Start Blender with the scene under that name, and leave it running. Then use the project as any other:

```sh
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup target/set.blend --python tools/blender/plates.py -- --session set > target/blender.log 2>&1 &
sleep 10
./velashot project still target/set.json --at 12 --engine linear -o target/set.png
./velashot project render target/set.json --engine linear --to 8 -o target/set.mov
kill %1
```

- Frames that Blender has rendered once are kept in `~/.stream-plate/frames` until you delete them. After any edit of the scene it renders them again.
- The script saves nothing in your scene, and puts its settings back after each frame.
- `project freeze` turns such a source into files, so that the project can be sent.

**It was tried with a Blender 5.3.1 that runs without a window.** Nobody has tried it with one that is open on the screen. What does not work is in [media.md](../port/media.md#live-plates-with-blender).

## Limits

- Bloodshot can put a running film on the timeline as `motion.take/1`. Projects read that format here, but the list of films that may answer is empty, as in Bloodshot. Render the film to a file first.
- `project render` draws more slowly than Bloodshot, which uses the GPU. The cut above, 180 frames at 1920 by 1080, took 3 seconds.
- The other limits, such as the number of clips and the size of files, are in `./velashot project schema --section limits --pretty`.
