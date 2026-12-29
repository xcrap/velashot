# What of Bloodshot is here, and what is not

Checked on 29 December 2026 at commit 863f75d, against Bloodshot c3226e3. Work that was finished up to commit 57e6115, and what goes in with this change, is taken out of the list of missing parts and named [at the end](#finished-since). The totals are those of 863f75d. The reports in `docs/port/` say how each part was ported. This file says what a user of Bloodshot will not find.

**In short:** the engine is here. I took 67 files from the rows marked done, and found a counterpart for every public function in them. What is missing lies around the engine: most simulations on the GPU, renders of a part of the picture, and stopping a frame in work.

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
| `verify` and `--lint` on a 3D film | partial | Both path trace every frame at 480 by 270 to look for broken and popping pixels. Upstream checks the numbers of the 3D scene and paints nothing | One frame of the example `still_life` took 20 seconds with 2 jobs, and the film has 120. With `--gpu --spp 8` all of them took 95 seconds | small |
| Part of a picture in a session or viewer: `rect`, `object` | partial | `tracecontrol.rect` and `.object` trace only that part. Sessions and the viewer do not call them yet, and answer that they cannot | Trying a material on one object costs a full frame | medium |
| Stopping a frame in work, and light that builds up sample by sample | partial | `tracecontrol.steps` shows 1, 2, 4 and more samples and ends with the normal picture, and a waiting command stops a painting. Workers and the preview do not use it yet: the preview gets finer in three steps | With a slow scene on the CPU, a change waits until the frame is done | medium |
| Simulations on the GPU: surfaces of liquids, impacts, sand, snow, particles, fire and smoke | replaced | These solvers run on the CPU. Only the liquid solver uses the GPU with `--gpu`, see [gpusolve.md](port/gpusolve.md) | Same kind of result, longer waits for large explosions | large |
| `performance --viewer`, `performance verify`, the page of `performance studio` | missing | They need Three.js, esbuild and gltf-validator. Node and Bun are here, those three packages are not, and somebody has to agree to download them | A captured performance cannot be looked at in the browser. The commands refuse and say why | medium |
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

**Never tried for real.** Each of these has tests, but only with a stand-in:

- The farm between two Macs. It ran with several workers on one Mac, and a script played SSH.
- Live pictures from a Blender with a window. They work with a Blender 5.3.1 that runs without one.
- The windows with a real mouse and keyboard. Tests feed them events.
- Films on a macOS older than 27.
- `performance godot-check` with Godot, which is not installed here.

## Left out on purpose

Bloodshot's releases, continuous integration and package scripts, `tools/transport` (measures its tracer on Linux), `tools/layouts` and `pipes` (records shared by Blood and C), `bench_render`, `frames_parity`, `python_files`, `liquid_benchmark` (Metal only), `perf/` (notes and old results), `fetch_materials` and `fetch-instruments` (their lists are empty or pending), and pictures that only upstream's tests use (`lola-orbit`, `lroc-orbit`, `honey-board`, `porcelain/stock`, `hex-app-icon`).

## What was compared and agrees

| List | Upstream | Result |
| --- | --- | --- |
| Flags | 497 | 141 are not named here. Nearly all belong to the farm, `shot` and `frames`, which came later, or to scripts. `track`, `qa`, `image`, `measure`, `sheet`, `contact`, `flow`, `score_sync` and `state_diff` have all of theirs |
| Film flags | 61 | All but one are here under their name. `--shutter-samples` is called `--samples` |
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
- **One of the 67 was not reachable:** `viewer_ipc` is ported as `workercontrol`, which nothing called. `velashot viewer` does since.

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
| `mac/pathtrace_sparse*`, `_impact*`, `_aether_r5` | native: not ported, matter: done | done: `tracesmoke*` |
| `mac/linear_render`, `linear_stack` | native: not here | done: `projecthostlinear`, `projectrenderlinear` |
| `stage/draw`, `effects/glow`, `turbulent_displace` | text: partial, stage and vector2d: done | done |
| `host/tests`: `pathtrace_transport`, `plume`, `sparse`, `multi_plume`, `cryo`, `pyro`, `pyro_stier` | tracer: not here, matter: done or partial | matter is right |

Six more rows were wrong, in look, bodies, mesh, vector2d, audio and edit. They are corrected. In all, 58 files stand in two tables with different answers. The rest differ only in wording: one table names the package, the other says done.

**Files that no table names**

- **Programs a user can miss:** none is left. `tools/farm`, `tools/viewer`, `tools/frames`, `tools/shot`, `docs/`, `skills/` and `scripts/performance/benchmarks` are here since.
- **Tests:** at 863f75d, 128 files with 38,524 lines had no row. [tests-host.md](port/tests-host.md) and [tests-sim.md](port/tests-sim.md) now go through them case by case.
- **Internal:** 54 shaders and headers of `src/mac`, the records in `src/gpu` and `src/*.h`.

## Finished since

| What | Where | Commit |
| --- | --- | --- |
| AAC decodes to the same bits. Camera light below black and above white is kept | `videoin`, `linear*` | e483ad7, 526ead4 |
| `--stills --json` counts objects, corners and triangles | `film` | e483ad7 |
| The two path traced pictures of the picture check. All 15 are compared now | `picturesolids` | 6b840cf |
| `--temporal-merge 1` and `2`, on the CPU and with `--gpu`. More samples are the better cure in most scenes, see the [guide](guide/films.md#render) | `tracewindow`, `tracemerge`, `tracemergewide` | 7dfefaa |
| Bloodshot's own colors in code windows | `kitcode` | de19066 |
| `velashot frames` and `velashot shot` | `commandsframes`, `commandsshot` | 625ad8d |
| The four marked clips for `performance benchmark` | `tests/performance/` | 625ad8d |
| Boxes that lay themselves out in rows, columns, stacks, grids and lists | `stagelayout` | 0c9fffb |
| EXR files with several layers, as Blender 5 writes them | `exr` | 3096908 |
| Scenes, meshes and materials that cannot be right are refused, and so is a scene that would fill the memory | `scenelimit`, `mesh`, `material`, `light` | 76de257 |
| Moving patches with their own paint, the place of paint in glTF files, levels of music as tracks, a test tone | `patch`, `meshio`, `audioscope`, `audio` | 76de257 |
| Intel's denoiser with `BLOODSHOT_DENOISE=oidn`, taken from Blender | `oidn` | ed7182b |
| Layers that move, fade and are cut together | `stage` | c3120e9 |
| Parameters that are a color, a text, a choice, a switch, a whole number, a time or a point | `film`, `filmparams` | d7a9352 |
| Rendering on several Macs with `velashot farm` | `farm*` | 449b271 |
| Steering an open window with `velashot viewer` | `commandsviewer`, `workersteer` | 449b271 |
| `render --timeout`, and a scout that skips solvers | `velashot`, `film` | 449b271, b6a48ce |
| Live pictures from a real Blender | `tools/blender/plates.py` | fdb4222 |
| Letters that join. The stage does it by itself, and `font.write` with a font from `font.joined` | `font`, `stage` | 7cae3f8, 109c85a |
| `verify` looks at the 3D scene of every frame. Edges behind clear glass stay sharp | `film`, `trace` | bb1c76d |
| `help` by task and for one command. Films and tools are built for macOS 13 or later | `velashot`, `native/build.sh` | fb3ff42 |
| The farm for macOS 13, with Intel's denoiser and layers | `farm*` | d3bc115 |
| The check before a render, with "pre-render verify failed" and `--no-verify` | `film`, `tools/lint.vel` | 57e6115 |
| Water, honey and other liquids solved on the GPU | `gpuliquid`, `gpusolve` | 1941ce1 |
| Render layers of any film with `--aov-dir` and `--aov`, or `BLOODSHOT_AOV_DIR` and `BLOODSHOT_AOV` | `tracecontrol`, `tracelayers`, `tracelayerswide`, `filmswitch` | d9eb1a9 |
| Render switches: `BLOODSHOT_BOUNCES`, `ADAPTIVE_ERROR`, `FILTER_GLOSSY`, `LIGHT_TREE`, `DENOISE`, and the time of each stage with `GPU_INFO` | `tracecontrol`, `filmswitch` | d9eb1a9 |
| No holes in bent layers. The test cases inside upstream's source files, and tests with damaged files | `docs/port/tests-host.md`, `docs/port/tests-sim.md` | f1f72a5 |
| The guides, and the skill for agents with 18 references and 17 films | [docs/guide](guide/README.md), [skills/velashot](../skills/velashot/SKILL.md) | with this change |
