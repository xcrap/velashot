# What of Bloodshot is here, and what is not

Checked on 29 December 2026 at commit 863f75d, against Bloodshot c3226e3. Work that was finished after that is marked. The reports in `docs/port/` say how each part was ported. This file says what a user of Bloodshot will not find.

**In short:** the engine is here. I took 67 files from the rows marked done, and found a counterpart for every public function in them. What is missing lies around the engine: render layers from the command line, Intel's denoiser, guides, rendering on several Macs, control of an open viewer, and a few small tools.

## How this was checked

- **Files.** A script looked up all 1,958 files of Bloodshot in the tables of the 23 reports. Files without a row, and files with two different answers, were judged by reading.
- **Names.** Every public function, constant, case and field of about 800 source files was searched for in the 566 packages. Most were renamed, so names without a match were read by hand in the sample below and for the lists that a user sees. Elsewhere they were only spot-checked.
- **Lists.** Flags, project verbs, JSON keys, presets and choices were compared one by one.
- **Reach.** For every package, a script checked whether a film, a tool or a command gets to it.

Nothing was built or run for this audit, and Bloodshot itself has never run on this Mac. So this file says that code exists and can be reached. That results are right is the business of the tests.

## Totals

Files / lines. Lines of pictures and fonts are counted like text and mean little.

| Area | Done | Partial | Replaced | Left out | Missing | Cannot work here | Tests without a row |
| --- | --- | --- | --- | --- | --- | --- | --- |
| src/host | 179 / 59,356 | 23 / 9,914 | 20 / 5,363 | 11 / 3,642 | | 14 / 5,212 | 60 / 17,815 |
| src/sim | 176 / 68,027 | | 1 / 227 | | | 2 / 349 | 26 / 8,612 |
| src/mac, gpu, vendor | 244 / 57,107 | 2 / 467 | 78 / 17,499 | | 2 / 606 | 3 / 972 | |
| src/project | 168 / 66,430 | 11 / 2,466 | 1 / 339 | 1 / 444 | | | 1 / 193 |
| src/stage | 111 / 31,891 | 1 / 568 | | | | | |
| src/character | 56 / 23,630 | | | | | | 16 / 4,394 |
| src/verify | 54 / 19,435 | 6 / 2,514 | | 1 / 123 | | | |
| src/geometry | 39 / 15,654 | 2 / 1,192 | | | | | 8 / 2,608 |
| src/core | 42 / 13,446 | 2 / 992 | | | | 1 / 180 | 4 / 1,367 |
| src/shading | 41 / 14,664 | 1 / 425 | 2 / 194 | | | | |
| src/scene | 15 / 4,645 | | | 3 / 771 | | | 1 / 325 |
| src/audio | 10 / 3,558 | 2 / 504 | | | | | |
| src/edit | 5 / 1,941 | | | | | | |
| src/cli | 14 / 1,241 | | | 3 / 986 | 1 / 118 | | |
| src/examples | 2 / 316 | | | | | | |
| src/linux, src/win | | | | | | 202 / 46,890 | |
| tools | 26 / 9,247 | 1 / 612 | | 28 / 8,673 | 33 / 9,484 | 10 / 2,070 | 11 / 2,551 |
| scripts | 7 / 1,309 | | | 18 / 3,424 | 14 / 2,347 | 4 / 1,445 | |
| docs, skills | 3 / 389 | | | 2 / 1,700 | 27 / 2,803 | | |
| assets | 40 / 10,357 | | | 9 / 10,096 | | | |
| Other | 6 / 2,050 | | 6 / 2,522 | 41 / 4,185 | | 3 / 66 | 1 / 659 |
| **All** | **1,238 / 404,693** | **51 / 19,654** | **108 / 26,144** | **117 / 34,044** | **77 / 15,358** | **239 / 57,184** | **128 / 38,524** |

- **Replaced:** other code does the job, such as Metal buffers and shader text that Vela callbacks or the translated shader stand in for.
- **Left out:** nobody who makes films needs it, such as Bloodshot's own releases and its build scripts.
- **Partial** counts parameters, render layers and control of the viewer, whose reports say done. The table below says why.
- The packages of Blood that Bloodshot uses (audio, materials, timeline) are ported too. The numbers do not include them.

## Not done yet

Everything here could work on this Mac. "Work" is a guess: small changes one package or command, medium changes several, large is a new area. The items that matter most come first.

| What | State | Why | What a user notices | Work |
| --- | --- | --- | --- | --- |
| Render layers of any film: `BLOODSHOT_AOV_DIR`, `BLOODSHOT_AOV` | partial | `traceaov` writes all 19 passes and more, but only a film that calls it gets them. No flag does | No depth, normals, mattes or light groups for compositing without changing the film. `measure aov-sheet` has nothing to read | small |
| Intel's denoiser: `BLOODSHOT_DENOISE=oidn` with its quality and guides | missing | It counts as left out because it is a library to download. But Blender is installed on this Mac and brings it, with the part for Metal, and upstream looks there too | `trace` has only its own filter. Upstream's guide uses Intel's for fine strands, for glass and for merged frames | medium |
| Guides: `docs/editing`, `cloth`, `films`, `setup`, `style`, `GLOSSARY`, the README of `performance` | missing | Never assigned to anybody | The README is the only introduction. Nothing explains editing, cloth or motion capture from start to end | medium |
| The skill for agents: `skills/bloodshot`, SKILL.md and 18 references | missing | Never assigned | An agent has to learn light, cameras, materials, simulation and checks from the source | large |
| Typed film parameters: colors, texts, choices, switches, whole numbers, points | partial | `commandsparams` has them with tests, but `film.control` takes only a number, and a film has no other way to declare one | `--set INK=#ff5500` or `--set TITLE=Hello` cannot be offered by a film. A color takes three numbers | medium |
| Render farm: `tools/farm`, `scripts/farm` | missing | No report names it | No rendering over several Macs. On one Mac, `--jobs`, `--chunk` and `rolls` split the work | large |
| Render switches: `BLOODSHOT_BOUNCES`, `DENOISE`, `ADAPTIVE_ERROR`, `FILTER_GLOSSY`, `LIGHT_TREE`, `GPU_INFO` | missing | Only `--spp` and `--gpu` exist | Finding out why a picture is noisy or slow means editing the film. No times for each stage | small |
| Merging neighbor frames: `--temporal-merge 1` and `2` | missing | In progress: `tracemerge`, `tracewindow` | The flag is refused. Moving 3D shots need more samples for the same noise | medium |
| Steering an open viewer: `scripts/view`, `tools/viewer` | partial | `workercontrol` and `workerchild` are tested, but nothing calls them | A script or an agent cannot make the open window play, pause, jump or report what is selected | medium |
| Boxes that lay themselves out: `ui.View` with rows, columns, grids, `Fill` and `Hug` | missing | The stage takes only fixed places. `native.md` mentions it in passing | Panels and lists need their coordinates worked out by hand. A longer text does not push its neighbor | large |
| Part of a picture in a session or viewer: `rect`, `object` | partial | The tracer renders whole frames. The answer says so | Trying a material on one object costs a full frame | medium |
| Stopping a frame in work, and light that builds up sample by sample | partial | A worker looks for commands between renders only. The preview gets finer in three steps | With a slow scene on the CPU, a change waits until the frame is done | medium |
| Simulations on the GPU: liquids, their surfaces, particles, fire and smoke solvers | replaced | The solvers run on the CPU. The GPU only traces | Same kind of result, longer waits for large liquids and explosions. Nobody has measured how much | large |
| `bloodshot frames`: stills and sheets from a movie at given frames | missing | No report names it | `sheet` reads movies and `review --around` shows a cut, but no command writes one frame of a movie as a file | small |
| `shot`: exact numbers for cues, springs, lenses and camera rolls as JSON | missing | No report names it | The functions exist in packages. Asking them takes a small program | small |
| `performance --viewer`, `performance verify`, the page of `performance studio` | missing | They need Three.js, esbuild and gltf-validator. Node and Bun are here, those three packages are not, and somebody has to agree to download them | A captured performance cannot be looked at in the browser. The commands refuse and say why | medium |
| Two 3D pictures of the picture check: `cli/picture_host`, `picture_check` | partial | In progress: `picturesolids` | A change in the tracer can pass `velashot pictures` unseen | small |
| The four examples for `performance benchmark` | missing | The command is here, its JSON files are not | Nothing to try the command with | small |
| `render --timeout` | missing | Listed in `commands.md` | A render that hangs has to be stopped by hand | small |
| Letters that join, on the stage | partial | `stage` and `font.write` set letters one at a time | No ligatures such as "fi" in stage text. `font.render` has them | small |
| Groups of layers with one shared pose, in a film: `stage/layer/transform` | partial | Only project files have groups | A film moves each layer, or draws the group on a plate first | small |
| Scout runs `setup` in full | partial | Upstream's scout skips simulations | `scout` is slow for films with a simulation | small |
| Levels of music as tracks of a timeline: `audio_analysis_levels` | partial | `audioscope.pictureLevels` returns the keys, nothing adds them | One loop in the film | small |
| `meter.blood`: a stereo test tone | partial | Only the tone is missing | None | small |
| `patch3d`: records and paint for each frame | partial | `spline.pose` gives the surface and its motion | A moving patch cannot carry its own paint | medium |
| `gltf3d`: the place that paint came from (`_GENERATED`) | partial | A mesh has no room for it | Such a file loads without it | small |
| Rules without a counterpart: `verify/visual`, `scene3d_material`, `scene3d_mat_ext`, `project_capacity` | partial | Most are limits of Metal's buffers, which do not exist here. Limits on how many a scene may hold are missing | A scene that is far too large is slow instead of refused | small |
| `scene3d_plume_lint` warnings | left out | They warn about upstream's other GPU backends | None | |
| Live takes in projects: `live_take`, `take_player` | partial | Upstream's list of producers is empty, so nobody can use it there either | None | |
| An installer and updates: `bloodshot_install`, `bloodshot_release`, Homebrew, AUR | left out | They publish Bloodshot's own programs | Velashot needs a checkout with the Vela compiler and Rust. There is no single program to install | medium |
| Partial in name only: `core/time`, `core/codec`, `measure/probe_cli`, `shader_registry`, `hdr_exposure.metal` | partial | Traits, packed records and Metal text have no use in Vela. `clock`, `seqhash`, `measureprobecli`, `stampink` and `film` do the job | None | |
| Tests that are partly ported: 23 files in `host`, `project` and `verify` | partial | The rest compares Metal pictures or belongs to another package | None directly | medium |

## Cannot work here

| What | Files / lines | Why |
| --- | --- | --- |
| Bloodshot for Linux and Windows, with wgpu, Vulkan, NVENC and VAAPI | 237 / 56,273 | Vela films run on macOS. `PORT.md` rules it out |
| `tools/lexicon` | 2 / 911 | Rules about the syntax of Blood |
| `--mannequin` with an FBX, `--motionbert` and `--motionagformer` | none | Upstream refuses all three too: its code ends with "not yet implemented in Blood" |

Two programs could be tried and have not been. **Blender** is installed here, but the live plates have only met a stand-in. **Godot** is not installed, and `performance godot-check` has only met scripts in its place.

## Left out on purpose

Bloodshot's releases, continuous integration and package scripts, `tools/transport` (measures its tracer on Linux), `tools/layouts` and `pipes` (records shared by Blood and C), `bench_render`, `frames_parity`, `python_files`, `liquid_benchmark` (Metal only), `perf/` (notes and old results), `fetch_materials` and `fetch-instruments` (their lists are empty or pending), and pictures that only upstream's tests use (`lola-orbit`, `lroc-orbit`, `honey-board`, `porcelain/stock`, `hex-app-icon`).

## What was compared and agrees

| List | Upstream | Result |
| --- | --- | --- |
| Flags | 497 | 141 are not named here. Nearly all belong to the farm, `transport`, `shot`, `frames` and scripts. `track`, `qa`, `image`, `measure`, `sheet`, `contact`, `flow`, `score_sync` and `state_diff` have all of theirs |
| Film flags | 61 | All there. `--temporal-merge` refuses 1 and 2 |
| Project verbs | 35 | All there |
| JSON keys and values of a project | 1,493 | 33 are absent, all internal labels or built from parts |
| Choices: eases, events, noise, blend modes, text reveals, stamps, minerals, trees, joints, liquids, debris, colliders, lint rules | all | All there, some under other names |
| Presets and constructors | 321 | 76 have another name. Those that I looked up exist |
| Film looks | 13 | All there: `gradelook` |
| Transitions, kit parts | 19 / 10 files | All there: `transition`, `kit*` |
| Material recipes | 20 | All there: `materialcatalog`, `materialrecipe` |
| Voices, drums, foley, cinema sounds | all | All there: `music`, `sfx`, `audiosynth`, `audioensemble` |
| Solvers | 15 folders | All there, on the CPU |
| Passes of a render | 19 | All there, plus position and motion. See the first row above |
| Error texts | 2,863 | 1,084 share less than a third of their words with ours. Most are about Metal, Linux or Blood's types, or say the same in other words. I read only a part of the list, so some checks of bad input may be missing |

## The sample

67 files marked done, 42,672 lines, spread over all reports, the largest of each.

- **42 files with public functions:** 362 functions. 55 had no similar name here. All of those turned up when I read our code, or are benchmarks and helpers of the test suite.
- **25 files with private functions only:** 591 functions, compared by name. 179 had no similar name in the package that the script guessed. I compared them with the function lists of the right packages and saw no feature missing. That is weaker evidence than reading the code.
- **One of the 67 is not reachable:** `viewer_ipc` is ported as `workercontrol`, which nothing calls.

| Report | Files |
| --- | --- |
| audio | ensemble, mix |
| bodies | spall, world, voronoi_shell, glass_craze |
| character | mechanics, retarget, occlusion_bench, fingers, skin_carton |
| cloth | self_contact, self_collision |
| commands | viewer_ipc, preview_dump, track_cli |
| edit | clock, json, verify_package, sample, ops_inverse |
| fields | lbfgsb, linalg |
| finish | occlude_letters, occlude_fit, follow |
| fluids | types, viscosity, liquid_skin, ocean_foam |
| linearview | linear_scopes, linear_proof |
| look | cinema, cinema_math |
| matter | dust, tree_species, emitter |
| media | probe_media, plate_freeze |
| mesh | glb_export, mesh3d_parts |
| motion | dsl, field |
| native | render_loop, viewer_app_ui, viewer_app, preview |
| project | project_path, render_audio, project_glyph |
| stage | lens, frame, rig2d |
| surface | tex2d_weave, tex2d_mineral |
| text | captions, glyph_effects |
| tracer | rig, scene3d |
| verify | picture_qa, trace_benchmark, sheet_cli, audit_luminance, audio_qa |

## Rows of the reports that need a correction

| File | The tables say | True |
| --- | --- | --- |
| `host/commands/params`, `params_json` | commands: done | partial: a film can only declare numbers |
| `host/worker/viewer_ipc` | commands: done | partial: nothing calls `workercontrol` |
| `mac/pathtrace_aov` | native: names `traceaov` | partial: no flag or command writes layers |
| `shading/grade/pass_reveal3d` | look: not started, tracer: done | done |
| `sim/fracture/talus`, `sim/terrain_light` | bodies: not started, fluids: done | done |
| `geometry/mesh/point3d`, `sphere_cloud3d` | mesh: not started and partial, tracer: done | done, and clouds are drawn |
| `geometry/svg`, the five parsing files | vector2d: partial without `strict_project` | done: `projecttextsvg` has it |
| `mac/pathtrace_sparse*`, `_impact*`, `_aether_r5` | native: not ported, matter: done | done: `tracesmoke*` |
| `mac/linear_render`, `linear_stack` | native: not here | done: `projecthostlinear`, `projectrenderlinear` |
| `stage/draw`, `effects/glow`, `turbulent_displace` | text: partial, stage and vector2d: done | done |
| `host/io/audio_files` | audio: partial, native: done | done |
| `project/doc/os_bridge`, `schema/varispeed`, `ops_apply_cli` | edit: partial | done since: locks, the sound of ramps and `--preflight` work |
| `host/tests`: `pathtrace_transport`, `plume`, `sparse`, `multi_plume`, `cryo`, `pyro`, `pyro_stier` | tracer: not here, matter: done or partial | matter is right |
| `host/tests/gpu_optics_tests` | linearview: not started, tracer: partly | partly |

58 files stand in two tables with different answers. The rest differ only in wording: one table names the package, the other says done.

**Files that no table names**

- **Programs a user can miss:** `tools/farm`, `tools/frames`, `tools/shot`, `tools/viewer`, `scripts/view`, `scripts/farm`, `docs/`, `skills/`, `scripts/performance/benchmarks`.
- **Tests:** 128 files with 38,524 lines, among them `avbd_tests`, `xpbd_tests`, `rigid_tests`, `ccd_tests`, `take_tests`, `encode_tests` and `render_resume_tests`. We have tests of our own for many of these subjects, such as cloth and rigid bodies, but nobody has compared them case by case. 11 of them belong to tools that are missing or left out.
- **Internal:** 54 shaders and headers of `src/mac`, the records in `src/gpu` and `src/*.h`.

**README.md, "What is missing",** names only Linux and Windows, the installer, `lexicon`, Intel's denoiser, the liquid benchmark and `performance verify`. It should also name the first dozen rows of "Not done yet".

## Finished or in progress since

- **Finished:** AAC decodes to the same bits (e483ad7), camera light below black and above white is kept (e483ad7, 526ead4).
- **Probably finished:** `--stills --json` counts objects, corners and triangles (e483ad7). `proof_slice --trace` copies that report, so its counts should no longer be 0, as `commands.md` still says. I did not run it.
- **In progress:** `--temporal-merge`, the two 3D check pictures, the GPU report.
