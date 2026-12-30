# What of Bloodshot is here, and what is not

**30 December 2026** · [Upstream review, comparisons and open work](port/refresh.md) tracks changes reviewed through Bloodshot 900e9fd. [Elastic simulation](port/elastic.md), [Metal compositing](port/linearview.md), the [Mac preview window](guide/editing.md) and [live performance capture and editing](guide/performance.md) now extend the historical port.

Checked on 29 December 2026 at commit d0d79ad, against Bloodshot c3226e3. The first check was at 711fa65. What was missing then and is here now stands [at the end](#finished-since-the-first-check). The GPU work on fires, plumes, steam, sprites, rivers and 2D films came after d0d79ad. The rows below cover it. The totals are still those of d0d79ad. The reports in `docs/port/` say how each part was ported. This file says what a user of Bloodshot will not find.

## Changes since the audit

The totals below describe the historical source audit. The six browser files that were missing then now have [implementations and tests](port/performance.md).

| Area | Current behavior |
| --- | --- |
| [Performance](guide/performance.md#watch-and-check-a-take) | `--viewer` builds an offline player for captures and compiled takes. Studio directs new variations. Verification checks the GLBs and samples playback with Three.js. |
| [Installer and updates](guide/install.md) | A signed macOS release bundles the compiler. Install from a local or HTTPS feed, check daily or update manually, and roll back. The publisher supplies the key and feed. |
| [Metal rendering](port/gpuwide.md) | Photon paths and filtering, light shafts, probe grids, reservoir construction, lighting analysis for picks and wide denoising share the translated renderer. |
| [Simulation](port/gpumpm.md) | Metal solves sand, snow, mud and jelly, including the separate rolling-sand model on large slopes. |
| [Text](port/gputext.md) and [linear previews](port/linearview.md) | Large text runs can use GPU glyph mapping, advances and kerning. Linear project previews can convert and scale pixels on Metal. |

The [recent review](port/refresh.md#changes-reviewed-through-bff3b01) covers the newer solids solver, contact and intersection tests, glTF import, light transport, smoke, CLI and output changes. The [next update](port/refresh.md#changes-reviewed-through-900e9fd) covers picture-cut detection and pipeline caching. Historical file counts cannot establish equivalence to a newer revision.

## How this was checked

- **Files.** A script looked up all 1,958 files of Bloodshot in the tables of the 29 reports. Files without a row, and files with two different answers, were judged by reading.
- **Names.** Every public function, constant, case and field of about 800 source files was searched for in the 605 packages. Most were renamed, so names without a match were read by hand in the sample below and for the lists that a user sees. Elsewhere they were only spot-checked.
- **Lists.** Flags, project verbs, JSON keys, presets and choices were compared one by one.
- **Error texts.** Those without a similar text here were read for `audio`, `core`, `shading` and `stage`. The two reports on tests cover the other folders.
- **Reach.** For every package, a script checked whether a film, a tool or a command gets to it. 457 are reached. The other 148 are for films to import, such as `pyroarc` or `stagepuppet`, or help the tests. So far only tests use them.

Files, names, flags, keys of a project, presets, error texts and reach were repeated at d0d79ad. The sample and the other lists are from 711fa65.

The totals and lists describe source coverage. Later [frame measurements](port/refresh.md) used actual builds of Bloodshot and Velashot on the same Mac.

## Historical totals at d0d79ad

Files / lines. Lines of pictures and fonts are counted like text and mean little.

| Area | Done | Partial | Replaced | Left out | Missing | Cannot work here | Tests without a row |
| --- | --- | --- | --- | --- | --- | --- | --- |
| src/host | 250 / 82,230 | 13 / 5,292 | 20 / 5,363 | 8 / 2,808 | | 14 / 5,212 | 2 / 397 |
| src/sim | 202 / 76,639 | | 1 / 227 | | | 2 / 349 | |
| src/mac, gpu, vendor | 248 / 58,440 | 1 / 102 | 77 / 17,137 | | | 3 / 972 | |
| src/project | 169 / 66,623 | 11 / 2,466 | 1 / 339 | 1 / 444 | | | |
| src/stage | 112 / 32,459 | | | | | | |
| src/character | 72 / 28,024 | | | | | | |
| src/verify | 55 / 20,001 | 5 / 1,948 | | 1 / 123 | | | |
| src/geometry | 49 / 19,454 | | | | | | |
| src/core | 46 / 14,813 | 2 / 992 | | | | 1 / 180 | |
| src/shading | 41 / 14,664 | 1 / 425 | 2 / 194 | | | | |
| src/scene | 16 / 4,970 | | | 3 / 771 | | | |
| src/audio | 12 / 4,062 | | | | | | |
| src/edit | 5 / 1,941 | | | | | | |
| src/cli | 15 / 1,359 | | | 3 / 986 | | | |
| src/examples | 2 / 316 | | | | | | |
| src/linux, src/win | | | | | | 202 / 46,890 | |
| tools | 73 / 22,671 | | | 26 / 7,896 | | 10 / 2,070 | |
| scripts | 15 / 2,145 | | | 18 / 3,424 | 6 / 1,511 | 4 / 1,445 | |
| docs, skills | 30 / 3,192 | | | 2 / 1,700 | | | |
| assets | 40 / 10,357 | | | 9 / 10,096 | | | |
| Other | 7 / 2,709 | | 6 / 2,522 | 41 / 4,185 | | 3 / 66 | |
| **All** | **1,459 / 467,069** | **33 / 11,225** | **107 / 25,782** | **112 / 32,433** | **6 / 1,511** | **239 / 57,184** | **2 / 397** |

- **Replaced:** other code does the job, such as Metal buffers and shader text that Vela callbacks or the translated shader stand in for.
- **Left out:** nobody who makes films needs it, such as Bloodshot's own releases and its build scripts.
- **Partial** is 21 files of tests and 12 of code. The table below names the code. Two belonged to `performance --viewer` and are now complete.
- **Done** includes the test files that [tests-host.md](port/tests-host.md) and [tests-sim.md](port/tests-sim.md) go through case by case.
- The packages of Blood that Bloodshot uses (audio, materials, timeline) are ported too. The numbers do not include them.

## Not done yet

Everything here could work on this Mac. "Work" is a guess: small changes one package or command, medium changes several, large is a new area. The items that matter most come first.

| What | State | Why | What a user notices | Work |
| --- | --- | --- | --- | --- |
| `verify` and `--lint` on a 3D film | replaced | They paint every frame at 480 by 270 with 4 samples to look for broken and popping pixels. Upstream checks the numbers of the 3D scene and paints nothing. `--lint --no-pixels` and the check before a render do the same here | `verify` finds more, but takes longer: 3 minutes with 2 jobs for the 120 frames of the example `still_life` | small |
| Remaining CPU passes | replaced | Hair mesh generation, unsupported stacks in the [linear project engine](port/linearview.md) and the steps in the [simulation report](port/gpusolve.md#coverage) still use CPU arithmetic | These steps still take CPU time with `--gpu` | large |
| Parts of [2D drawing](port/gpu2d.md) | replaced | Short or complex text, path edges, folded-sheet depth, custom pixel functions, small pictures and some individual grading passes run on the CPU | The Mac comparisons check the pictures | |
| `scene3d_plume_lint` warnings | left out | They warn about upstream's other GPU backends | None | |
| Live takes in projects: `live_take`, `take_player` | partial | Upstream's list of producers is empty, so nobody can use it there either | None | |
| Partial in name only: `core/time`, `core/codec`, `measure/probe_cli`, `shader_registry`, `hdr_exposure.metal`, `scene3d_material`, `scene3d_mat_ext`, `project_capacity` | partial | `film` adds shutter samples with `gpupaint` on the GPU or `canvas` on the CPU. `clock`, `seqhash`, `measureprobecli`, `stampink`, `verifyscene` and `projecthostplayer` cover the other functions | None | |
| Tests that are partly ported: 21 files in `host`, `project` and `verify`. Two more have no row: `pathtrace_oidn_medium_tests` and `gpu_print_tests` | partial | The rest compares Metal pictures or belongs to another package. Intel's denoiser and the print look have tests of their own here | None directly | medium |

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
| Flags | 497 | 93 are not named here. Nearly all are words of scripts, of `tools/transport`, `bench_render`, `lexicon` and the installer, or go to other programs such as curl and Godot. `track`, `qa`, `image`, `measure`, `sheet`, `contact`, `flow`, `score_sync` and `state_diff` have all of theirs. `proof_slice --profiles` tells the compiler's own times and is left out |
| Film flags | 61 | All there. `--shutter-samples` is called `--samples`. The flags that steer an open window belong to `velashot viewer` |
| Project verbs | 35 | All there |
| JSON keys and values of a project | 1,493 | 33 are absent, all internal labels or built from parts |
| Choices: eases, events, noise, blend modes, text reveals, stamps, minerals, trees, joints, liquids, debris, colliders, lint rules | all | All there, some under other names |
| Presets and constructors | 321 | 76 have another name. I looked up each of them, and all exist or need no function of their own |
| Film looks | 13 | All there: `gradelook` |
| Transitions, kit parts | 19 / 10 files | All there: `transition`, `kit*` |
| Material recipes | 20 | All there: `materialcatalog`, `materialrecipe` |
| Voices, drums, foley, cinema sounds | all | All there: `music`, `sfx`, `audiosynth`, `audioensemble` |
| Solvers | 15 folders | All there, on the CPU. With `--gpu`, liquids, their surfaces, impacts, fires, plumes, the light in dense smoke and steam, sprites, rivers, MPM materials, guide hair, embedded solids and large sand slopes can run on the GPU |
| Passes of a render | 19 | All there, plus position and motion |
| Error texts | 2,863 | 1,078 share less than a third of their words with ours. Most are about Metal, Linux or Blood's types, or say the same in other words. In the four folders that I read, no check that a film needs is missing |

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

## Files with two answers

69 files stand in two tables of the reports with different words, such as the name of a package in one and "done" in the other. None of them contradict each other any more. The wrong rows that the first check found are corrected.

**Files that no table names**

- **Tests:** two, named in the table of missing parts. At the first check it was 128 files with 38,524 lines.
- **Internal:** 53 shaders and headers of `src/mac`, the records in `src/gpu` and `src/*.h`.

## Finished since the first check

| What | Where | Commit |
| --- | --- | --- |
| AAC decodes to the same bits. Camera light below black and above white is kept | `videoin`, `linear*` | 4a39779, 378eaf9 |
| `--stills --json` counts objects, corners and triangles | `film` | 4a39779 |
| The two path traced pictures of the picture check. All 15 are compared now | `picturesolids` | 49bd9c2 |
| `--temporal-merge 1` and `2`, on the CPU and with `--gpu`. More samples are the better cure in most scenes, see the [guide](guide/films.md#render) | `tracewindow`, `tracemerge`, `tracemergewide` | 35607e2 |
| Bloodshot's own colors in code windows | `kitcode` | 9693b2f |
| `velashot frames` and `velashot shot` | `commandsframes`, `commandsshot` | fe2ce54 |
| The four marked clips for `performance benchmark` | `tests/performance/` | fe2ce54 |
| Boxes that lay themselves out in rows, columns, stacks, grids and lists | `stagelayout` | b0767a4 |
| EXR files with several layers, as Blender 5 writes them | `exr` | 3c2ee13 |
| Scenes, meshes and materials that cannot be right are refused, and so is a scene that would fill the memory | `scenelimit`, `mesh`, `material`, `light` | b16325f |
| Moving patches with their own paint, the place of paint in glTF files, levels of music as tracks, a test tone | `patch`, `meshio`, `audioscope`, `audio` | b16325f |
| Intel's denoiser with `BLOODSHOT_DENOISE=oidn`, taken from Blender | `oidn` | 1e5d7e0 |
| Layers that move, fade and are cut together | `stage` | 51feb44 |
| Parameters that are a color, a text, a choice, a switch, a whole number, a time or a point | `film`, `filmparams` | c02b884 |
| Rendering on several Macs with `velashot farm` | `farm*` | 1586a83 |
| Steering an open window with `velashot viewer` | `commandsviewer`, `workersteer` | 1586a83 |
| `render --timeout`, and a scout that skips solvers | `velashot`, `film` | 1586a83, 58017da |
| Live pictures from a real Blender | `tools/blender/plates.py` | 48c1110 |
| Letters that join. The stage does it by itself, and `font.write` with a font from `font.joined` | `font`, `stage` | 7d38494, 33e5a70 |
| `verify` looks at the 3D scene of every frame. Edges behind clear glass stay sharp | `film`, `trace` | c3c9c86 |
| `help` by task and for one command. Films and tools are built for macOS 13 or later | `velashot`, `native/build.sh` | e7b4a58 |
| The farm for macOS 13, with Intel's denoiser and layers | `farm*` | 113798c |
| The check before a render, with "pre-render verify failed" and `--no-verify` | `film`, `tools/lint.vel` | 9f54a16 |
| Water, honey and other liquids solved on the GPU | `gpuliquid`, `gpusolve` | 2e718a4 |
| Surfaces of liquids and impacts on the GPU, and `liquid.calm` for fine water | `gpusurface`, `gpuburst`, `liquid` | fed6cfa |
| Fires and plumes of smoke and dust on the GPU | `gpufire`, `pyrofire`, `pyroair` | c33f953 |
| Fine detail and glow of fires on the GPU | `gpuflare`, `pyroflame`, `pyroflare` | 6ff430d |
| Light in dense smoke and steam on the GPU, and thin steam without broken pictures | `gpusteam`, `tracesmoke*` | f1584e2 |
| Sprites on the GPU: their places and the painting | `gpusprite`, `particle`, `stagepaint` | b9749f3 |
| Rivers on the GPU: the ground with its stones and light, the flood, rapids and the picture | `gpuriver`, `river`, `riverflood`, `riverrapids`, `riverview` | a00e4cb |
| 2D painting, shutter blur, effects, stamps, film looks and movie frame conversion on the GPU | [gpu2d](port/gpu2d.md), including [cloth](port/gpucloth.md) and [lens cards](port/gpulens.md) | 1d7b60b, 48bdc8b |
| `rect` and `object` in a session | `film`, `commandssession`, `tracecontrol` | 3f5c830 |
| Stopping a picture in work, and light that builds up in the preview and in `--view-worker` | `preview`, `worker`, `tracecontrol` | 3f5c830 |
| Render layers of any film with `--aov-dir` and `--aov`, or `BLOODSHOT_AOV_DIR` and `BLOODSHOT_AOV` | `tracecontrol`, `tracelayers`, `tracelayerswide`, `filmswitch` | e3017b9 |
| Render switches: `BLOODSHOT_BOUNCES`, `ADAPTIVE_ERROR`, `FILTER_GLOSSY`, `LIGHT_TREE`, `DENOISE`, and the time of each stage with `GPU_INFO` | `tracecontrol`, `filmswitch` | e3017b9 |
| No holes in bent layers. The test cases inside upstream's source files, and tests with damaged files | `docs/port/tests-host.md`, `docs/port/tests-sim.md` | b64e8f5 |
| The guides, and the skill for agents with 18 references and 17 films | [docs/guide](guide/README.md), [skills/velashot](../skills/velashot/SKILL.md) | 2f8f02d |
