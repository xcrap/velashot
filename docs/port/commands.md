# commands

The command-line tools, the worker that keeps a film open, tracking from a movie, and the performance compiler.

## Coverage

| Upstream file | State | Notes |
| --- | --- | --- |
| host/commands/command, cli, cli_parse, cli_tests .blood | done | `commandsfilm`, with `--around`, `--pad` and `--dump-layout` in `packages/film` |
| host/commands/params, params_json .blood | done | `commandsparams` |
| host/commands/session, session_proto, session_region .blood | done | `commandssession`, for films with `--session`. `packages/film` traces a rectangle or an object alone, see "Parts of a picture in a session" in native.md |
| host/commands/run_film.blood | done | By `packages/film` |
| host/worker/viewer_worker.blood | done | `worker`, for films with `--view-worker`. Light builds up over several requests with `accum`, and `interruptible` lets the next request or a space stop a picture |
| host/worker/viewer_child, viewer_child_proto, viewer_child_tests .blood | done | `workerchild` |
| host/worker/viewer_ipc.blood, host/viewer/viewer_app_input.blood (`viewer_handle_cmd`) | done | `workercontrol` carries the messages and `workersteer` obeys them, see Differences |
| tools/viewer, viewer_tests .blood, scripts/view | done | `commandsviewer`: `velashot viewer COMMAND`, or `velashot view COMMAND` |
| host/worker/viewer_interrupt.blood | done | `worker` and `packages/film` stop a picture in work. In `workercontrol`, a waiting command ends the wait for a better picture |
| host/tracking/track_cli, track_cli_tests, track_mask .blood | done | `commandstrack`, `velashot track` |
| host/tracking/track_pin, track_pin_json, track_clone .blood | done | `commandspin` |
| host/tracking/track_decode.blood | done | Replaced by `videoin`, see Differences |
| host/tracking/track_surface.blood | done | `commandstrack` on `mediasurface` and `mediacylinder` |
| host/tracking/track_plane, track_recovery .blood | done | `mediaplane`, `mediarecovery` |
| host/viewer/preview_dump, preview_dump_tests .blood | done | `commandslayout`. `packages/film` and `capturelayout` have the flag and the times |
| host/character/performance.blood, cli/performance_sample.blood | done | `commandstake` |
| host/character/performance_compiler, performance_json .blood | done | `commandscarry`, `commandsmocap` and [`commandsweb`](performance.md). The FBX and ONNX options are refused as upstream does |
| host/character/performance_cli, performance_cli_args, performance_interop, performance_mocap_tests .blood | done | `commandsperformance`, `velashot performance` |
| host/character/performance_godot.blood | done | `commandsgodot`, `tools/godot`. Tested with programs in place of Godot, never with Godot itself |
| host/character/performance_studio.blood | done | `commandsstudio` serves the page from `compile --viewer` on loopback. The tests exercise a real socket |
| scripts/performance/verify.mjs, bundle.mjs, viewer.html and viewer.js | done | [`commandsweb`](performance.md) and `tools/performance` include the offline player and the independent runtime check |
| cli/track_points.blood | done | `tools/track.vel` |
| cli/qa.blood | done | `tools/qa.vel` on `packages/qa` |
| cli/measure, sheet, probe .blood | done | `tools/measure.vel`, `tools/sheet.vel`, `tools/probe.vel` on `measurecli`, `measuresheetcli`, `measureprobecli` |
| cli/bloodshot, bloodshot_tests .blood | done | Replaced by the launcher `velashot` and `tools/run.sh` |
| scripts/lib/render.sh, the short film commands | done | `tools/film.sh`: `velashot list`, `params`, `inspect`, `frame`, `strip`, `beats`, `verify`, `scout`, `proof`, and `render --timeout` in the launcher |
| host/commands/cli.blood `--no-verify`, the check before a render | done | `packages/film`, see [native.md](native.md). `velashot render` stops with "pre-render verify failed" at a mistake in the layout, a 3D scene or the sound. `--no-verify` and the preset `previs` go without the check, and `velashot verify FILM` shows every finding. `velashot run FILM --lint --no-pixels` is the same check alone |
| cli/bloodshot_install, bloodshot_release .blood | not started | They install and publish Bloodshot's own binaries, over the network |
| cli/performance.blood | done | `tools/performance.vel` |
| cli/sky_meter.blood | done | `commandssky`, `velashot daylight` |
| cli/viewer.blood | done | `velashot view`, by `packages/viewer` |
| cli/project, project_render .blood | done | `tools/project.vel` on `projectcli`, which lists what it does not do yet |
| cli/picture_host.blood | done | `picturesolids`, by its own agent. See docs/port/finish.md, "The two path traced pictures" |
| cli/liquid_benchmark.blood | not started | Times liquids on Metal, which the port does not have |
| cli/trace_benchmark.blood | done | `tools/trace_benchmark.vel` on `measurebench` |
| tools/catalog, catalog_scan, catalog_recipes, catalog_tests .blood | done | `commandscatalog`, `velashot catalog` |
| tools/flow, flow_strip, flow_png, flow_tests .blood | done | `commandsflow`, `velashot flow` |
| tools/contact_print, contact_print_tests .blood | done | `commandscontact`, `velashot contact` |
| tools/review, review_core, review_media, review_modes, review_tests .blood | done | `commandsreview`, `commandsreviewdiff`: `velashot lab`, `diff` and `review --around` for movies |
| tools/review_project.blood | done | `commandsreviewproject`, all modes of `velashot review` for project files, tested on real ones |
| tools/rolls, rolls_media, rolls_tests .blood | done | `commandsrolls`, `velashot rolls` |
| tools/score_sync.blood | done | `commandsscore`, `velashot score_sync` |
| tools/state_diff, state_diff_cli, state_diff_tests .blood | done | `commandsstate`, `velashot state_diff` |
| tools/proof_slice, proof_slice_io, proof_slice_tests .blood | done | `commandsproof`, `velashot proof_slice`. `--trace` tells the times and the counts that a film prints with `--stills --json` |
| tools/picture_check.blood | done | `commandspictures`, `velashot pictures`. All 15 pictures are approved, the two path traced scenes included. `text-scaled` differs from Bloodshot's on purpose, see Differences |
| tools/frames .blood | done | `commandsframes`, `velashot frames` |
| tools/shot, shot_tests .blood | done | `commandsshot`, `velashot shot` |
| scripts/performance/benchmarks | done | `tests/performance`, with the numbers of Bloodshot's README as a test |
| tools/lexicon, lexicon_tests .blood | not started | Rules about Blood's own syntax (`pub`, `priv`, semicolons, test blocks) and Bloodshot's folders. Vela has none of them |

`tools/image.vel` runs `measureimage`, `tools/golden.vel` runs `capturegolden`, and `tools/pick.vel` is the second half of `velashot run FILM --pick`.

## Functions

`velashot catalog PACKAGE` prints every signature with its comment. The entry points are:

- `commandscatalog.read(root, mut words, mut facts, mut places, mut paths) -> Result<bool>`
- `commandsparams.gather(setting, flagged, flag, sets, mut edits) -> Result<bool>`, then one call per control and `commandsparams.check(book, edits)`
- `commandsfilm.request`, `commandsfilm.preset`, `commandsfilm.shotRange`, `commandsfilm.distances`
- `commandssession.serve(film, sets, bind, picture)`
- `commandstrack.answer(args) -> Answer`, `commandstrack.trackMovie`
- `commandspin.load(path, least) -> u64[]`, `commandspin.at(pin, frame, policy, mut quad) -> Result<Pose>`
- `commandsreviewproject.run(root, args, mut out, mut err) -> u64`, all of `velashot review`
- `commandsflow.run`, `commandscontact.run`, `commandsreview.run`, `commandsrolls.run` and `commandsscore.run`, all `(args, mut out, mut err) -> u64`
- `commandslayout.json(list, about, names, times, lens) -> string` and `commandslayout.table(list, about, lens) -> string`
- `commandsperformance.run(root, args, mut out, mut err) -> u64`, `commandsmocap.capture(doc, asked, path) -> Result`, `commandscarry.library(...)`, `commandsgodot.check(...)`
- `commandsstate.compare(mut d, before, after, limit, oldKnobs, newKnobs) -> string`, `commandspictures.judge(approved, drawn, proof, approve) -> Result<Verdict>`, `commandssky.meter(path) -> Result`
- `commandsviewer.run(root, args, mut out, mut err) -> u64` sends a message, and `workersteer.obey(...) -> string` answers it in the viewer
- `commandsframes.run(root, args, mut out, mut err) -> u64`, `commandsshot.cue`, `commandsshot.spring`, `commandsshot.lens`, `commandsshot.roll`
- `commandstake`: motion files, and new files that never replace an old one
- `commandssheet`: pages of tiles with labels, and pictures at another size
- `commandsmedia`: ffmpeg, ffprobe and folders for work in progress
- `workerchild.open`, `workerchild.render`, `workerchild.stop`, and `worker` on the other side
- `commands`: text, paths, numbers, times, arguments, JSON by offset, `publish` and `finish`

A tool is a function `run(args, mut out, mut err) -> u64` that gives the exit status. Its file in `tools/` only calls `commands.given` and `commands.finish`. `tools/run.sh NAME` builds it when a source changed. A tool that is not ported ends with status 1 and says so. An unknown name ends with status 2.

## Differences

- Tracking: `videoin` gives any frame by its time, so the seek index, the ffmpeg pipe and the retry without a seek are gone. Grey comes from the 8-bit BGR of the decoder. Corners are f64. Wording of `--help` is new.
- Flow: PNG files go through ImageIO, so a damaged one gets a message without upstream's detail. Movies go through `videoin`.
- Contact: tiles are scaled here with a Lanczos filter and letters are blended in linear light. ImageIO writes the JPEG, with qualities from 0.98 to 0.82 in place of ffmpeg's 1 to 5.
- Rolls: `inspect` shrinks pictures with the filter of `packages/capture`, so a frame at the edge of the limits can be judged another way. A cut's film gets `--samples`, the name that films here have for `--shutter-samples`.
- Review: PNG files are compared without ffmpeg. Labels are always letters from the system's fixed-width font, and the small copies of `--max-edge` have their own Lanczos filter. `--around` reads movies through `videoin`, so pictures have the colors that macOS decodes, and any steady movie takes seconds.
- Review of projects: the frames for one preview go into a file that it reads, in place of a pipe that stays open. Pictures are scaled and compared here and not by ffmpeg. The film of a take is `.build/FILM`.
- Launcher: `velashot help` groups the commands by task and needs no compiler, and `velashot help COMMAND` explains one. Films and tools are built for macOS 13 or later, or for the version in `MACOSX_DEPLOYMENT_TARGET`, so that the farm can use older Macs. They have only run on macOS 27.2.
- Tools: `tools/run.sh` compares checksums, so an older file that is moved into place also counts as a change.
- Score sync: the correlation comes from a transform of its own and can differ in the sixth decimal.
- Worker: `accum` works for films with a 3D scene, up to 1024 samples. An `add` that does not go on from the picture before begins again, as `reset` does, and `accum_spp` tells. A picture that was stopped keeps none of its light. Films that expose on their own, with `traceaov.render` or `packages/tracetime`, give all samples at once. A draft has 4 samples and cannot be stopped. `part_count` is known after a pick has hit something, and `trans` is null.
- Layout: `id` is the number that a film gives an item with `stage.name`, as text, and null without one. A frame records where its camera is and not its speed, so `moving` is null, and `cuts` and `tracks` are empty. `flags` and `face` are numbers of `stage`. Clips are not cut to the frame. A tag on an overlay does not follow the camera. Text set with `stage.perform` is outlines and not listed.
- Performance: `godot-check` writes below `.build/godot`, and a linked folder is followed 32 deep. The studio gives a visitor ten seconds.
- Tests: `tests/commandsstaged.py` runs `inspect`, `state_diff`, `strip`, `proof_slice` and `rolls` on a real film with a stage, through the real launcher. `tests/commandsreviewproject.py` and `tests/commandspictures.py` do the same for projects. A script stands in for Godot, which is not on this Mac. Other scripts play a film, the launcher or `velashot project` to record the flags they get, or to fail in a way that a real film does not.
- State diff: it reads what `--dump-layout TIME --json` prints. Runs and boxes match by the number from `stage.name`. Items without one form a group, and the answer only says whether the group is the same.
- Proof slice: the film can be a name, which gets built. PNG files are read here instead of by ffmpeg, and the page is scaled by `commandssheet`. The compiler's own times (`--profiles`) are left out.
- Pictures: projects come from `tests/projects`. The approved pictures are in `tests/pictures` and were drawn here, because this port smooths edges in another way than Metal. Each one was compared with Bloodshot's by eye and by numbers first. `text-scaled` differs: Bloodshot's picture cuts the large word at x 341, which is where the frame ends for a layer that is not moved first. Its current source moves such a layer inside the frame before scaling it (`project_rest_shift`), and so does this port. The word is no longer cut on the right. The tail of its last letter still is, because a layer is as high as the frame. Everything left of x 341 differs only at edges, by at most 42 of 255.
- Daylight: numbers are doubles, so they have more digits.
- Session and worker: `packages/film` has the loops, because a callback cannot hold the film's `draw`. It uses the functions of `commandssession` and `worker` for every request and answer. Their own `serve` is for programs that are no films, such as the tests.
- Viewer: `velashot view` listens in `.build/view/control` below the checkout, or in `--control-dir` or `$VELASHOT_VIEWER_DIR`. Only the user may read the folder, and a folder that others can read is refused. One viewer listens in a folder. A second one says so and runs without it.
- Viewer commands: `set NAME=VALUE` and `set --reset` are new. `set` takes parameters of every kind with the values and messages of a film's `--set`, and changes all of them or none. `highlight` takes a place and no `--draw-index`, because parts have no numbers here. `screenshot` waits up to ten seconds for the final picture and tells with `settled` whether it was. `mode split` without a second picture is an error. The state also has `parameters` (a list of `name` and `value`, where times, colors, texts and choices are text), `settled`, `fps`, `playlist_title` and `library_len`, and has no `help_open`, `part_count`, `window_w`, `window_h` nor the times inside a render. Its `selected_part` has the fields of a review file.
- Viewer start: `velashot view` takes names and files in place of `--open`, and `--compare FILE` follows the file it belongs to. The window has one size, and `--size` is that of the pictures.
- Viewer library: the entries of a script and the films of the project are one list, entries first. `playlist-select` takes any row of it. `camera` moves the camera of a film without a 3D scene without a visible effect.
- Frames: any movie that macOS plays, with a changing rate too, where upstream reads H.264 only. More than two channels of sound become two. The whole sound is held in memory, so `--no-audio` helps with a long movie. Colors at hard edges differ from ffmpeg's by 1.9 codes on average.
- Shot: numbers above a billion, rates of sound above a million and springs above a million seconds are refused, because the sums would not fit.
- Session: control characters in JSON are written as `\u000a`.

## Requests

- `packages/gpu`: the part count and the transmission of a material without a pick.

## Language gaps

None beyond docs/LANGUAGE_GAPS.md.
