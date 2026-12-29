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
| media/loudness.blood | done | `projectmedialoudness` |
| media/loudness_dec.blood | done | `projectmediadecimal` |
| media/take.blood, take_parts, take_compose | done | `platetake` |
| media/live_take.blood | partial | `projectmediatake`. Upstream's list of producers is empty, so it refuses every `motion.take/1`. The refusals are ported, the code behind them is not |
| media/take_player.blood | not started | It plays the producers of that empty list, so nothing in upstream can reach it. The other end, `--take-source` in a film, exists |
| plate/exr_input.blood | done | `plateexr`. The frame patterns are in `projectdocsave` |
| plate/exr_sequence.blood | done | `platesequence`. The renderer has to supply the function that draws |
| plate/plate_ipc.blood | done | `platelive`. No socket between player and provider, see Differences |
| plate/plate_freeze.blood | done | `platefreeze`, and the provider in `platelive` |
| plate/plate_wire.blood, plate_wire_codec, plate_wire_decode | done | `medialive`, by the native agent. `platewire.ask` connects it to `platelive` and `platefreeze` |
| media/conform_tests.blood, loudness_tests, pictures_tests, probe_media_tests | done | In `tests/` under the names of the packages |

New here, without a file in upstream:

| Package | What it does |
| --- | --- |
| `projectmediacache` | Files that can be made again, each checked against its SHA-256, with limits for size, number and age |
| `projectmediaproxy` | Small ProRes copies of large movies for a quick preview |
| `projectmediareel` | Decoded pictures and sound at a project time |
| `projectmediarelink` | Finds missing files again |
| `projectmediapcm`, `projectmediaout` | Sound for analysis; options and output files that the commands share |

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
| `platelive.layers`, `begin`, `update`, `prefetch`, `fetch`, `stats` | Live plates |
| `platesequence.render(mut d, path, doc, summary, out, revision, how, draw)` | EXR sequence export |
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

`platewire.ask` is the connection to a running Blender with the stream-plate add-on. The functions of `platelive` that need one take it as their last argument.

## Times

Apple M4 Pro with other work running (load 21 to 28), best of 12 runs:

| | H.264, 1080p, a key frame every 48 | ProRes, 1080p |
| --- | --- | --- |
| Probe a file | 31 ms | 26 ms |
| Open a reel and read the first picture | 140 ms | 249 ms |
| One picture at a random time | 21 ms | 11 ms |

`ffprobe` alone took 35 ms in one run beside these. It is almost all of the time of a probe. A file that was not touched since is not probed again in the same process.

## Differences

- `conform_required` is not the end for an FFV1 recording: with a cache folder a reel converts it and reads the copy.
- `ffmpeg` and `ffprobe` have no time limits. Their errors show the last 600 bytes; upstream shows up to 1200.
- The texts for a broken EXR file are those of `exr`.
- Paths with a line break are refused where another program has to read them.
- A take whose folder has `%` or `#` in its name is imported with `files` instead of a pattern, which could not name it.
- Upstream's player asks its provider for plates over a socket. Here both are one program, so `platelive.fetch` is a plain call and its text protocol is gone.
- The message about `lights` in a live source says "edit lights in a scene script", because `ba run` does not exist here.
- `freeze` builds each take in a hidden folder, checks it and then moves it. Upstream writes in place, so a failure leaves half a take. It also refuses a source whose `percentage` is not 100: its frames would not have the size in their own manifest.
- `exr_sequence` reads every frame back whole to check it. The elapsed time is measured in whole milliseconds, at least one.
- Files are compared by device, number, size and times, like upstream, but a source is read by its path and not through an open handle.

## Requests

- **Native agent:** a time limit for `host.ask`, longer error texts from it, and a call that reads a part of a file.
- **Renderer:** the `draw` function for `platesequence.render`, the answer to `projectdocscene.Need.Plates` with `platelive.layers`, and `platelive` in the player.

## Not tried

- A real Blender. `tests/platewire` plays the add-on on a real socket; the tests of `platelive` and `platefreeze` use a stand-in inside the program.
- Frames of the real renderer in an exported EXR sequence. The test uses flat pictures and the real mixer.

## Language gaps

None beyond LANGUAGE_GAPS.md, but two that cost time:

- `[a, b, c]` with computed values makes bytes. `whole = [0, 0, u64(w), u64(h)]` compiles and stops at run time with `byte exceeds 255` once a value is larger. Nothing warns before that.
- A field of a record in a `Result` cannot be read in one step: `info.value.size` gives `[nested_field] assign 'info.value' to a local before using its 'size'`.
