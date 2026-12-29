# commands

The command-line tools, the worker that keeps a film open, and tracking from a movie. The performance compiler and part of the tools are still being ported.

## Coverage

| Upstream file | State | Notes |
| --- | --- | --- |
| host/commands/command, cli, cli_parse, cli_tests .blood | partial | `commandsfilm`. `--around` and `--dump-layout` as text are missing: a film has no typed times and no layout tree yet |
| host/commands/params, params_json .blood | done | `commandsparams` |
| host/commands/session, session_proto, session_region .blood | partial | `commandssession`. A rectangle or an object renders the whole frame and says why |
| host/commands/run_film.blood | done | By `packages/film` |
| host/worker/viewer_worker.blood | partial | `worker`. A frame in work cannot be interrupted, and the light builds up inside one render |
| host/worker/viewer_child, viewer_child_proto, viewer_child_tests .blood | done | `workerchild` |
| host/worker/viewer_ipc.blood | done | `workercontrol` |
| host/worker/viewer_interrupt.blood | partial | `workercontrol`. Only the check for a waiting command |
| host/tracking/track_cli, track_cli_tests, track_mask .blood | done | `commandstrack`, `velashot track` |
| host/tracking/track_pin, track_pin_json, track_clone .blood | done | `commandspin` |
| host/tracking/track_decode.blood | done | Replaced by `videoin`, see Differences |
| host/tracking/track_surface.blood | done | `commandstrack` on `mediasurface` and `mediacylinder` |
| host/tracking/track_plane, track_recovery .blood | done | `mediaplane`, `mediarecovery` |
| host/character, the nine files | not started | |
| cli/track_points.blood | done | `tools/track.vel` |
| cli/measure, qa, probe, sheet .blood | not started | Waits for the `run` functions of the measure packages |
| cli/bloodshot, bloodshot_tests .blood | not started | The launcher is `velashot` |
| cli/bloodshot_install, bloodshot_release .blood | not started | Installs and publishes Bloodshot |
| cli/performance, performance_sample .blood | not started | |
| cli/project, project_render, picture_host, sky_meter, viewer .blood | not started | |
| cli/liquid_benchmark, trace_benchmark .blood | not started | |
| tools/catalog, catalog_scan, catalog_recipes, catalog_tests .blood | done | `commandscatalog`, `velashot catalog` |
| tools/flow, flow_strip, flow_png, flow_tests .blood | done | `commandsflow`, `velashot flow` |
| tools/contact_print, contact_print_tests .blood | done | `commandscontact`, `velashot contact` |
| tools/review, review_core, review_media, review_modes, review_project, review_tests .blood | not started | |
| tools/rolls, rolls_media, rolls_tests, score_sync .blood | not started | |
| tools/state_diff, proof_slice, picture_check .blood | not started | |
| tools/lexicon .blood | not started | Checks names of Blood code |

`tools/image.vel` runs `measureimage`, and `tools/pick.vel` is the second half of `velashot run FILM --pick`.

## Functions

`velashot catalog PACKAGE` prints every signature with its comment. The entry points are:

- `commandscatalog.read(root, mut words, mut facts, mut places, mut paths) -> Result<bool>`
- `commandsparams.gather(setting, flagged, flag, sets, mut edits) -> Result<bool>`, then one call per control and `commandsparams.check(book, edits)`
- `commandsfilm.request`, `commandsfilm.preset`, `commandsfilm.shotRange`, `commandsfilm.distances`
- `commandssession.serve(film, sets, bind, picture)`
- `commandstrack.answer(args) -> Answer`, `commandstrack.trackMovie`
- `commandspin.load(path, least) -> u64[]`, `commandspin.at(pin, frame, policy, mut quad) -> Result<Pose>`
- `commandsflow.run(args, mut out, mut err) -> u64`
- `workerchild.open`, `workerchild.render`, `workerchild.stop`, and `worker` on the other side
- `commands`: text, paths, numbers, times, arguments, JSON by offset, `publish` and `finish`

A tool is a function `run(args, mut out, mut err) -> u64` that gives the exit status. Its file in `tools/` only calls `commands.given` and `commands.finish`. `tools/run.sh NAME` builds it when a source changed. A tool that is not ported ends with status 1 and says so. An unknown name ends with status 2.

## Differences

- Tracking: `videoin` gives any frame by its time, so the seek index, the ffmpeg pipe and the retry without a seek are gone. Grey comes from the 8-bit BGR of the decoder. Corners are f64. Wording of `--help` is new.
- Flow: PNG files go through ImageIO, so a damaged one gets a message without upstream's detail. Movies go through `videoin`.
- Worker: `progressive` and `accum` are accepted and do nothing (`accum_spp` is 0). A draft has 4 samples. `part_count` is known after a pick has hit something, and `trans` is null.
- Session: control characters in JSON are written as `\u000a`.

## Requests

- `packages/host`: a wait for a worker with a limit in milliseconds.
- `packages/gpu`: the part count and the transmission of a material without a pick.

## Language gaps

None beyond docs/LANGUAGE_GAPS.md.
