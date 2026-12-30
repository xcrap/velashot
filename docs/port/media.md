# Media: the source files of a project, and plates

Everything here works on the document tree of `projectdoc` and runs on macOS with `ffmpeg` and `ffprobe` in the search path. No package changes, moves or deletes a source file. Every output is written under a private name beside its final one and renamed when it is complete.

## Coverage

Paths are below `src/project/`.

| Upstream file | State | Where |
| --- | --- | --- |
| media/probe.blood, probe_media, probe_mkv | done | `projectmediaprobe`, and the `probe` command in `projectmedia.sources` |
| media/pictures.blood | done | `projectmediapictures`. The decoding is `projectmediareel` |
| media/conform.blood, conform_media, conform_plan | done | `projectmediaconform` |
| media/audio_keys.blood | done | `projectmediakeys` |
| media/gain_envelope.blood | done | `projectmediagain` and the [clip volume guide](../guide/editing.md#automate-clip-volume) |
| media/loudness.blood | done | `projectmedialoudness` |
| media/loudness_dec.blood | done | `projectmediadecimal` |
| media/take.blood, take_parts, take_compose | done | `platetake` |
| media/live_take.blood | partial | `projectmediatake`. Upstream's list of producers is empty, so it refuses every `motion.take/1`. The refusals are ported, the code behind them is not |
| media/take_player.blood | not started | It plays the producers of that empty list, so nothing in upstream can reach it. The other end, `--take-source` in a film, exists |
| plate/exr_input.blood | done | `plateexr`. The frame patterns are in `projectdocsave` |
| plate/exr_sequence.blood | done | `platesequence`. `projectlinearwrite.sequence` draws its pictures |
| plate/plate_ipc.blood | done | `platelive`. No socket between player and provider, see Differences |
| plate/plate_freeze.blood | done | `platefreeze`, and the provider in `platelive` |
| plate/plate_wire.blood, plate_wire_codec, plate_wire_decode | done | `medialive`, by the native agent. `platewire.ask` connects it to `platelive` and `platefreeze` |
| render/metal_exec.blood, the half for `--engine linear` | done | `projectlinearwrite.render` |
| ../mac/linear_writer_mac.m, shaders/linear_writer_pack | done | `projectlinearwrite`. The movie itself is `encode` |
| ../mac/linear_plate_mac.m | done | Writing and the frame hash in `projectlinearwrite` and `platesequence`, reading in `projecthostlinear` by the renderer |
| ../mac/linear_seq_cache_mac.m, the pictures that come from Blender | done | `projectlinearlive`. The cache for the preview belongs to the renderer |
| media/conform_tests.blood, loudness_tests, pictures_tests, probe_media_tests | done | In `tests/` under the names of the packages |
| ../host/tests/linear_interop_tests.blood | done | `tests/projectlinearinterop` has what [linearview.md](linearview.md) does not name elsewhere |

New here, without a file in upstream:

| Package | What it does |
| --- | --- |
| `projectmediacache` | Files that can be made again, each checked against its SHA-256, with limits for size, number and age |
| `projectmediaproxy` | Small ProRes copies of large movies for a quick preview |
| `projectmediareel` | Decoded pictures and sound at a project time |
| `projectmediarelink` | Finds missing files again |
| `projectmediapcm`, `projectmediaout` | Sound for analysis; options and output files that the commands share |
| `tools/blender/plates.py` | Blender's end of the live plates, written for this project. Upstream's add-on is not needed |

## Functions

Each package documents its calls at the top. The ones that others use most:

| Call | For |
| --- | --- |
| `projectmedia.look` | The answer to every question of `projectdocvalid.check` |
| `projectmedia.bias`, `starts`, `select` | What `projectdocscene` and `projectdocpose` ask |
| `projectmediareel.open`, `pictureAt`, `read`, `sound`, `close` | A picture or sound at a project time |
| `projectmediareel.linearPicture(path, layer, field, mut plate)` | One EXR file as a plate |
| `projectmediapcm.decode`, `about`, `sample` | 16-bit sound for analysis |
| `projectmediacache.find`, `stage`, `publish`, `trim`, `sourceHash` | The cache |
| `projectmediaproxy.prepare(mut d, summary, side, cache)` | All small copies, before workers start |
| `platetake.check`, `compose`, `start` | Takes. `start` is `projectdocsave.start` that also opens a `take.json` |
| `platelive.layers`, `begin`, `update`, `prefetch`, `ready`, `fetch`, `settled`, `stats` | Live plates |
| `projectlinearlive.begin`, `rendered`, `settled`, `stats` | The same for a scene that is about to be drawn, with either engine: its live rows become lists of files |
| `projectlinearwrite.render(mut d, project, staged, codec, how, jobs)` | One EXR file or a ProRes 4444 movie from the linear engine, with frame hashes |
| `projectlinearwrite.helps()` | The first line of a program that renders. `projectrender.helps` calls it |
| `platesequence.render(mut d, path, doc, summary, out, revision, how, draw)` | EXR sequence export. `draw` is `projectlinearwrite.sequence` |
| `platesequence.write(folder, frame, picture)` | One frame of it |

Commands of the `project` program, each without its verb:

| Verb | Call |
| --- | --- |
| `probe` | `projectmedia.sources(mut d, inputs, pictures)` |
| `conform` | `projectmediaconform.command(args)` |
| `audio-keys` | `projectmediakeys.command(args)` |
| `loudness` | `projectmedialoudness.command(args, mix)`, with `projectrendermux.mix` |
| `import-take` | `platetake.command(args)` |
| `freeze` | `platefreeze.command(args, platewire.ask)` |
| `relink` (new) | `projectmediarelink.command(args)` |

`relink PROJECT.json [--from FOLDER]... [--cache FOLDER] [--remember] [--emit-ops]` changes nothing. It lists the missing files and answers with guarded edits for `project apply`. A file whose hash is known is only accepted with that hash. A file found by its name alone says `"match":"name"`. When two files fit equally well it takes neither and lists both.

`platewire.ask` is the connection to a running Blender. The functions of `platelive` that need one take it as their last argument.

## Live plates with Blender

Start Blender with the scene and leave it running:

```sh
Blender --background --factory-startup set.blend --python tools/blender/plates.py -- --session set
```

A project then names the session: `"set":{"type":"stream_plate","blend":"set.blend","session":"set","frames":24}`. The script installs nothing and changes no settings of Blender. It puts every setting of the scene back after a render. Frames go to `FOLDER/frames`, where `FOLDER` is `BLOODSHOT_PLATE_RUNTIME_DIR` or `--folder`.

macOS allows 103 bytes for the path of a socket. In a folder with a longer path, the script puts the socket into a private folder of its own in `TMPDIR` or `/tmp`, which only the user can open, and removes it at the end. The record of the session names the real place, so programs find it. `tests/platesblender` tries both.

Tried with Blender 5.3.1 without a window, on a scene whose colors are known. `tests/platesblender` does it again, and on a Mac without Blender it says so and tries only the script and the protocol.

| Verb | With a real Blender |
| --- | --- |
| `validate`, `inspect`, `scopes` | Work |
| `still`, `render` | Work with both engines: PNG, EXR, folders of EXR files, ProRes and H.264. Values are exact in linear light |
| `preview` | Works with both engines and shows edits in Blender. A scene that was loaded again finds its old frames |
| `freeze` | Works. It refuses unsaved edits unless `--allow-dirty` is there |
| `import-take` | Works on what `freeze` made, without Blender |
| `mediastream` in a film | Works |

Also tried: two sessions in one project, cameras by name, `frame_origin`, reversed clips, Cycles on the CPU and the GPU, EEVEE, files with several layers, and a shadow that multiplies the picture below it.

What does not work, all as in upstream unless noted:

- `percentage` below 100 with the linear engine. It is refused after the render, because the size does not fit. The other engine enlarges the picture.
- A role such as `shadow_mult` without its name in `layers`. The script does not switch passes on either: Blender has to have them.
- A depth pass with sky behind it. Blender writes 10,000,000,000 there, more than a 16-bit canvas can hold.
- Any scene but the one that is active in Blender.
- Not tried: the script in a Blender with a window. It uses a timer there.

Single runs at 1920x1080 with a load of 27 to 34, with a scene of one square:

| | New frames | Frames seen before |
| --- | --- | --- |
| `still`, Cycles with 1 sample | 0.30 s | 0.20 s |
| 8 frames to ProRes, Cycles | 1.1 s | 0.6 s |
| 8 frames to H.264, Cycles | 1.0 s | |
| `still`, EEVEE with 4 samples | 0.52 s | 0.26 s |
| 8 frames to ProRes, EEVEE | 2.1 s | 0.64 s |
| Jump in the preview, linear engine | 180 ms | 72 ms |

## Times

Apple M4 Pro with other work running (load 21 to 28), best of 12 runs:

| | H.264, 1080p, a key frame every 48 | ProRes, 1080p |
| --- | --- | --- |
| Probe a file | 31 ms | 26 ms |
| Open a reel and read the first picture | 140 ms | 249 ms |
| One picture at a random time | 21 ms | 11 ms |

`ffprobe` alone took 35 ms in one run beside these. It is almost all of the time of a probe. A file that was not touched since is not probed again in the same process.

The linear engine at 1920x1080 with an EXR sequence as its source (load 55, one run):

| | Time |
| --- | --- |
| Convert a frame for ProRes | 76 ms |
| Convert a frame to HALF and hash it | 34 ms |
| Encode a frame as EXR | 82 ms |
| 32 frames of ProRes, 1 process | 4.9 s |
| 32 frames of ProRes, 10 processes | 1.5 s |
| 32 EXR files, 10 processes | 1.1 s |

## Differences

- `conform_required` is not the end for an FFV1 recording: with a cache folder a reel converts it and reads the copy.
- Probing and conforming have the time limits of upstream, from 10 seconds to 3 minutes. When one is hit, the message is "ffprobe did not end within 25 s". The conversions that only exist here, small copies and sound for the cache, have none.
- The texts for a broken EXR file are those of `exr`.
- Paths with a line break are refused where another program has to read them.
- A take whose folder has `%` or `#` in its name is imported with `files` instead of a pattern, which could not name it.
- Upstream's player asks its provider for plates over a socket. Here both are one program, so `platelive.fetch` is a plain call and its text protocol is gone.
- The message about `lights` in a live source says "edit lights in a scene script", because `ba run` does not exist here.
- `freeze` builds each take in a hidden folder, checks it and then moves it. Upstream writes in place, so a failure leaves half a take. It also refuses a source whose `percentage` is not 100: its frames would not have the size in their own manifest.
- `exr_sequence` reads every frame back whole to check it. The elapsed time is measured in whole milliseconds, at least one.
- The linear engine draws with several processes, so its live plates are all rendered before the first frame. Upstream asks for each while it draws, and its export commands refuse live plates. At the end of an export every Blender session is asked once more, and a session that changed spoils the film.
- The codes for ProRes are computed with twice the precision of upstream's graphics card, so the last of 16 bits can differ.
- Upstream gives the ProRes encoder 10 seconds for a frame and 30 for the end. `encode` waits up to 60.
- Files are compared by device, number, size and times, like upstream, but a source is read by its path and not through an open handle.

## Requests

None are open. Done since the first version of this file: time limits, longer error texts, accents in them and reading a part of a file in `host`, and all commands with `--engine linear`.

## Not tried

- `tools/blender/plates.py` in a Blender with a window, and upstream's own add-on.
- A camera recording from a real camera in the linear engine. The tests make small 10-bit HEVC movies.

## Language gaps

None beyond LANGUAGE_GAPS.md, but three that cost time:

- A byte buffer cannot get a new value under its old name (`[buffer_rebind] use a fresh name for a new buffer`), so a function that may fail fills a buffer of its caller and answers with a bool.
- `[a, b, c]` with computed values makes bytes. `whole = [0, 0, u64(w), u64(h)]` compiles and stops at run time with `byte exceeds 255` once a value is larger. Nothing warns before that.
- A field of a record in a `Result` cannot be read in one step: `info.value.size` gives `[nested_field] assign 'info.value' to a local before using its 'size'`.
