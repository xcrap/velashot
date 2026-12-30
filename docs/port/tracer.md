# tracer

The path tracer for scenes with every feature of upstream's CPU renderer. Run `./velashot test world trace bsdf camera light published worldcast worldwide bsdfwide lightdome tracesolid tracesurface tracelens tracewide worldgroom worldrod tracemist tracepane tracefire tracephoton tracereservoir traceprobe tracetime tracestellar traceaov tracereveal tracepick scene scenemodel scenerig camerasupport cameraframe cameracrane tracemap traceweather bsdfcloth tracethin traceball traceskin traceair tracevolume tracelamp tracemask tracefuzz tracefilter tracebars tracematte tracescene tracesample tracemirror scenepane scenesurvey tracesteam tracewindow tracemerge tracemergeonce tracecontrol tracelayers traceflat`. `run --gpu` on `tests/tracemerge.vel` checks the merge on the graphics chip.

Two renderers live side by side:

- `trace.render` draws plain scenes from `world.build`.
- `tracewide.render` draws scenes from `worldwide.build`, which hold everything else.

### Layered surfaces

`material.coatColor` specifies the tint of a round trip through the coating at normal incidence. The internal-reflection term applies this tint once per round trip. Fuzz contributes to the diffuse light layer, so suppressing glossy highlights on a light keeps the soft pile visible.

Subsurface materials accept a metallic fraction below one or a metallic map. A fully metallic texel reflects at the surface. In Burley diffusion, each remote exit is accepted with probability `1 - metallic` using the filtered red channel of a standalone map and blue of a packed metallic-roughness map. The random walk applies the dielectric fraction at entry. A packed ORM map shared by occlusion, roughness and metallic shading is sampled once. Run `./velashot test material bsdfwide traceskin tracefuzz tracesurface` to check these cases.

## Coverage

Paths are below `src/`. In the first table they start at `linux/trace/`.

| Upstream file | State | Notes |
| --- | --- | --- |
| integrate.c, integrate_medium.h, integrate_plate.h | done | In `tracepath` and `tracewide`. `tracewide.part` renders a crop |
| surface.c, surface_detail.h | done | In `tracesurface` and `tracegrain`. `tests/tracegrain` works out the noise, agate, knit, weaves and grains a second time from upstream's formulas |
| mat_ext.c, mat_ext.h | done | In `tracesurface`, `tracemap`, `traceweather`, `tracestack`. The flat record of `material` replaces the packing |
| maps.c, maps.h | done | In `tracemap` |
| bsdf.c, fuzz.h, cloth_microcyl.h, fiber.c | done | In `bsdfwide`, `bsdffuzz`, `bsdfcloth`, `bsdffiber` |
| subsurface_walk.h | done | In `traceskin`, with the profile of surface.c |
| medium.c, medium.h, medium_walk.h | done | In `tracevolume` and `traceveil` |
| groom.c | done | In `worldgroom` |
| spheres.c, spheres_shade.h | done | In `worldcast` and `tracesurface` |
| light.c, aperture.h, transport.h | done | In `light`, `tracelamp`, `traceveil`. The tree over many lights is in `lighttree` |
| dome.c | done | In `lightdome` |
| stellar.c, stellar.h | done | In `lightstar` and `tracestellar` |
| pane.c | done | In `tracepane` and `tracepath` |
| air.c, air.h | done | In `traceair` and `tracemist` |
| shafts.c | done | In `traceshaft` |
| photon.c | done | In `tracephoton` |
| probes.c, probes.h | done | In `traceprobe` |
| reservoir.c, reservoir.h | done | In `tracereservoir` |
| filter.c | done | In `trace`, which had it. The plan now sets the coverage filter and both spreads. Clear glass follows `atrous` of `mac/shaders/pathtrace_resolve.metal.inc`, see Differences |
| guide.c, history.c, history.h, project.c | done | In `tracetime` |
| aov.c, aov.h | done | In `traceaov` |
| fire/rays.c, pt_char of fire/leaf.c, fire.h | done | In `tracefire`. The rest of `fire/` is in the `pyro` packages |
| scene.c, bvh.c, world.h | done | In `worldwide` and `worldcast` |
| sampling.c, sampling.h, math3.h | done | In `trace`, `tracelens`, `vec` |
| print.h | done | The negative print of a material, in `tracepath` |
| reveal.h | done | In `tracereveal` |
| pick.h | done | In `tracepick`. `capturepick`, of another agent, does the `--pick` option and the reports |
| scene_validate.h | done | `material.problems` checks materials. Lights, panes, mists, shells, transforms, cameras and plans are checked by the functions that make them |
| host/ffi/temporal_merge.blood, mac/pathtrace_history_merge_mac.m, mac/shaders/pathtrace_merge.metal.inc (below `src/`) | done | In `tracewindow`, `tracemerge` and `tracemergewide`, for both renderers, on the CPU and the GPU. See "Frames that share their light" |
| chart.c | left out | An instrument for upstream's own tests of the air estimator. No picture uses it |
| packet4.h | left out | Groups of four rays only save time with vector instructions, which Vela does not offer |

| Upstream file | State | Notes |
| --- | --- | --- |
| scene/ies.blood | done | In `lighties` |
| scene/daylight.blood | done | In `lightday` |
| scene/environment3d.blood | done | In `lightdome`, and .hdr files in `lightday`. A dome is part of the draft, so another one for each frame needs no function |
| scene/scene3d_lights.blood | done | In `light`, `scene` and `lightdome` |
| scene/scene3d_surfaces.blood | done | In `tracepane`, `worldwide` and `scene` |
| scene/photography.blood | done | In `camera`, `light`, `scene` and `cameraframe` |
| scene/scene3d.blood | done | `Trace3D`, `Fog` and `Air3D` are the plan of `traceplan`. `Scene3D` is the draft of `worldwide` |
| scene/scene3d_abi.blood, scene3d_cam_abi.blood | not applicable | They pack records for Metal and C. The World replaces them |
| scene/budget.blood | not applicable | It warns before a pass goes over the 4096 triangles and 256 effects of a Metal pass. `canvas` and `draw` have no such limits |
| scene/assembly/* | done | In `scenerig`. Rigs take materials and maps of the draft, not paths of pictures. Finishes from files are in `scenemodel` |
| scene/camera/support.blood | done | In `camerasupport` |
| scene/camera/viewfinder.blood | done | In `cameraframe` |
| scene/camera/crane3d.blood | done | In `cameracrane` |
| scene/camera/survey.blood | done by `river` | See docs/port/fluids.md |
| geometry/mesh/point3d.blood | done | In `light.point` |
| sim/organic/groom3d.blood, sim/xpbd/groom_rod.blood | done | In `worldgroom` and `worldrod` |
| shading/grade/pass_reveal3d.blood | done | In `tracereveal`. It needs no GPU of its own: it works on the finished canvas and the film |
| skills/bloodshot/examples/fur_detail.blood | done | `fur_detail.vel` |

Numbers from upstream's tests in `host/tests/`:

| Tests | State |
| --- | --- |
| pathtrace_shutter, pupil, telephoto, shadow_group, rough_glass, sss, skin, nested, mist, history, matte, light_group, reveal, studio, film, pane, aov, linux_photon, photon_spectral, restir, hair, fiber, openpbr | ported |
| pathtrace_texmaps, pom, paint, weathering, weave, cloth_shader, cloth_sheer, mat_ext, linux_mat_ext_masks, finish, fuzz, spheres, spheres_detail, swatch16, hdr16, thin | ported |
| pathtrace_vol3d, medium_light, linux_medium, volume_boundary, fog_air, air_box, environment, light_tree, spot_flux, lights_fog, point, linux_parity | ported |
| pathtrace_denoise_albedo, atrous, adaptive, kernel, gpu_pathtrace, gpu_pathtrace_lighting | ported |
| pathtrace_photon | ported, without its five tests of MetalRT. Caustics of the sun, a cache of caustics in space and bumped receivers exist only in Metal |
| pathtrace_sampling | ported, without the four that switch Metal's kernels or samplers, and without its orbital lanes |
| pathtrace_footprint | ported. The moving bars behind glass have a scene and limits of their own |
| pathtrace_pyro | the three about rays. The others test the solver and belong to the pyro packages |
| pathtrace_groom | the comb and its limits. The others test Metal's caches |
| pathtrace_crop_pick | crops and picks. The options are in `capturepick` |
| pathtrace_color | the colors of vertices in `tracescene`. `meshio` tests the file |
| pathtrace_linux_aov, linux_aov_media | the passes, mattes and `specularAa`. The others test wgpu and messages |
| pathtrace_optics | ported, without the faint sheets in the albedo pass. Only Metal lets the color behind them through |
| gpu_optics | the printed holdout and the seam of a dome. The rest tests grading and film writing, which other packages own |
| shot (`scene/assembly`), shot_install | ported, without the files that shot_install reads |
| pathtrace_blood_card | not ported. It compares gates of the fluid packages. Here, `published` and `tracescene` check that a plain wall returns its albedo |
| pathtrace_transport, plume, sparse, multi_plume, cryo, pyro_stier | done or partial in the packages of smoke, see [matter.md](matter.md) |
| temporal_merge, pathtrace_temporal_merge, pathtrace_temporal_cloth | ported in `tracewindow` and `tracemerge`, with upstream's scenes and limits. Its parts for meshes in banks and captured windows have no counterpart. `film` tests the option |
| pathtrace_overrides, linux_light_tree, linux_aov; parts of session | ported in `tracecontrol` and `tracelayers` |
| pathtrace_ties, deform, dynmesh, post, oidn, wgpu, sync, blas | not applicable. They test the buffers, queues and options of Metal, wgpu and OIDN |

These parts of ported tests are missing, each for a reason:

- Bit-for-bit comparisons with a second renderer, with banks of buffers and with 8-bit against 16-bit pictures. There is one renderer here, and maps hold doubles.
- Limits of upstream's tables, such as 64 volumes and the order in which cached textures leave.
- A flame inside a volume of Metal's plume.
- Upstream clamps `specular_weight` above 1. `material.problems` refuses it.

## Layouts

All numbers are doubles stored with `floatBits`, unless "whole" says otherwise.

### The World

Words 0 to 12 follow ARCHITECTURE.md. A material takes `w[10]` = 192 words. A scene of `worldwide` always has a nonzero word 13. It holds the feature bits:

| Bit | Name | A scene with |
| --- | --- | --- |
| 1 | `isWide` | anything at all from `worldwide` |
| 2 | `hasAlpha` | a map that cuts holes |
| 4 | `hasMasks` | objects hidden from some rays |
| 8 | `hasGlass` | glass or other solids |
| 16 | `hasPanes` | something that shadow rays pass through |
| 32 | `hasNested` | solids inside each other |
| 64 | `hasDispersion` | glass that splits colors |
| 128 | `hasHoldout` | holdouts |
| 256 | `hasVolume` | smoke or cloudy media |
| 512 | `hasFiber` | hair |
| 1024 | `hasSkin` | light under the skin |
| 2048 | `hasMotion` | things that move while the shutter is open |
| 4096 | `hasCards` | cards that mirrors show and shadow rays pass |

| Word | Content |
| --- | --- |
| 14, 15 | objects: first word and number |
| 16 | words of a triangle attribute, 64 |
| 17, 18 | lights: first word and number |
| 19 | root of the tree of instances, or 0 |
| 20, 21 | balls: first word and number |
| 22 | first pose. A pose is three axes and an origin, 12 doubles |
| 23 | number of stored triangles, which only instances show |
| 24 | dome, or 0 |
| 25, 26 | mists: first word and number |
| 27, 28 | faces of panes: first word and number |
| 29 | fire, or 0 |
| 30, 31 | boxes that keep mists clear: first word or 0, and number. 16 words each, described in `tracemist` |

`packages/worldwide/worldwide.vel` names the words of objects (`object...`) and triangle attributes (`extra...`). `light.vel` names those of a light (48 words, `...At`) and of the table that picks lights (`table...`). Domes, mists, panes, fires and grooms are described at the top of `lightdome`, `tracemist`, `tracepane`, `tracefire` and `worldgroom`.

Three words of an object describe cards and shells:

| Word | Content |
| --- | --- |
| 13 `objectDuty` | whole, bits: `isCard` 1 shines like a lamp but blocks nothing, `isFrontOnly` 2 shines to the front only, `isGlossOnly` 4 lights only by reflections, `isShell` 8 a clear shell with a thickness |
| 14 `objectLoss` | the share of its light that highlights do not get |
| 15 `objectShell` | the thickness of a shell |

In a scene with a volume, bits 3 to 5 of an object's mask (`objectMask`) repeat bits 0 to 2 for every object that is not the edge of an open volume. A ray that must pass such edges uses its mask shifted by `onlySolid`. A reader that wants only the three kinds of rays takes the low three bits.

`worldwide.build` also makes smaller copies of every map, which stand after the full one, and drops volumes that neither take nor give light.

`worldwide.build` adds words to its copy of each material:

| Word | Content |
| --- | --- |
| 188 `derived` | whole: which costly parts it needs |
| 189 `rock` | whole: 1 for bare ground, 2 for the Moon |
| 190 `surveyMap` | whole: a finer slope map of a measured body |
| 163 to 168 | the radius, relief and map area of a measured body. It has no smoke inside, so these words are free |

### The film

`tracewide.shoot` returns the raw film, one block for each pixel, row by row from the top left. A block has 18 words and then the layers that the plan asks for.

| Word | Content |
| --- | --- |
| 0 to 2, 3 | diffuse light and its variance, with exposure |
| 4 to 6, 7 | all other light and its variance: gloss, glass, lamps and sky seen directly |
| 8 to 10 | shading normal in world space, mean over the samples |
| 11 to 13 | color of the surface, 0.002 to 1. 1 for glass, sky and mixed pixels |
| 14 | depth along the view axis. 60000 where nothing is |
| 15 | roughness. Below 0 for clear glass and for nothing |
| 16 | distance from the surface to what it reflects, or 0 |
| 17 | whole: what the pixel shows, see below |

| Value of word 17 | Meaning |
| --- | --- |
| below `w[15]` | the number of an object, as `worldwide.place` and `instance` return it |
| 0x80000000 + n | light n |
| 0xFFFFFFFD | only a reflection in a glass surface |
| 0xFFFFFFFE | several of them meet in this pixel |
| 0xFFFFFFFF | nothing |

The layers follow in this order. `tracewide.layerAt(layers, layer)` gives the first word of one.

| Layer | Words | Content |
| --- | --- | --- |
| `airLayer` 1 | 9 | rgb light from the air, rgb light of the sky, rgb share that passes the air |
| `matteLayer` 2 | 3 | shares of the matte groups 1, 2 and 3 |
| `groupLayer` 4 | 24 | rgb light of the light groups 0 to 7 |
| `placeLayer` 8 | 3 | the point in object space |
| `starLayer` 16 | 1 | light of the disk of a star, for the flare |

### Auxiliary outputs

`traceaov.render` writes one file for each pass, `DIR/fTICK_NAME.exr`: linear HALF rgba, ZIP. `traceaov.plate(w, o, film, pass)` gives the same pixels as a plate of `packages/exr` without a file. The film must hold the layers of `traceaov.layers(passes)`.

| Pass | Bit | Pixels |
| --- | --- | --- |
| albedo | 0 | rgb |
| normal | 1 | world xyz, -1 to 1, not remapped |
| roughness | 2 | the same number three times, below 0 for clear glass and nothing |
| depth | 3 | along the view axis, three times. At most 65000 |
| diffuse, specular | 4, 5 | the two halves of the light, before the denoiser |
| id | 6 | a color for each object. Alpha 0 where nothing is or several meet |
| volume, sky, transmittance | 7, 8, 9 | the parts of the air layer |
| matte | 10 | the three matte groups as red, green and blue |
| group0 to group7 | 11 to 18 | light of one light group |
| position | 19 | world xyz in the middle of the shutter. Alpha 0 without an object |
| motion | 20 | pixels to the right and down from the opening to the closing of the shutter |

Any film writes them with `--aov-dir`, through `tracecontrol.layers`. `traceaov.wanted` takes these names, separated by commas. `light_groups` means all eight groups. No name means the first seven passes. Position and motion are new.

### The plan

`traceplan.plain()` returns 192 words with upstream's defaults. `packages/traceplan/traceplan.vel` names and explains each word: sampling, sky, lens, reservoirs, history, fog, air and probes. The first 64 words have the layout of `trace.render`.

## Frames that share their light

`--temporal-merge 1` or `2` averages a frame with one or two frames on each side, moved to where their surfaces are now, before the denoiser. The parts:

- `tracewindow` chooses the frames, holds their raw light in the store of `host` and tells the renderer what to do. It uses the host notes 96 to 119. `film` calls it.
- `tracemerge` is the average. It follows a surface by its triangle and the place on it, so one way serves things that move, turn and bend.
- `trace.render` and `tracewide.render`, `over` and `overWith` look at `tracewindow.stage()`: 0 renders as always, 1 keeps the raw light and leaves the canvas alone, 2 merges. The denoiser then works on the average.

While a window is open, `world.build` and `worldwide.build` add words after the last node, which no header word points to: for each stored triangle its number before the trees were made, then the number of triangles and `tracewindow.mark`. A renderer can ignore them. Without a window a World is the same as before, bit for bit.

These keep the frame's own light: lamps in view, glass, and the pixels beside them; hair that moves; a mesh with other triangles; a surface that turns by more than 25 degrees in a frame. A scene with a sphere cloud, a plate behind it or `traceplan.past` is not merged at all. Other light, sky, materials, maps, bounces or exposure, and a box of smoke that moves or changes, are a cut.

Measured on the CPU at 64 by 48 (first line) and 96 by 54, without the denoiser. The error is against many samples, the shimmer is the change between frames of a still scene:

| Scene | One frame | Three | Five |
| --- | --- | --- | --- |
| Room, 16 samples, error | 0.0061 | 0.0041 | 0.0038 |
| Room, shimmer | 0.0087 | 0.0034 | 0.0023 |
| Turning box under a moving camera, 16 samples, error | 0.036 | 0.027 | 0.024 |

Soft shadows that move lag behind a little, because a surface keeps its place while its light changes. In cloth that slides over a wall, the denoised picture was not better with the merge: errors of 0.0026 with five frames and 0.0023 with one, at 8 samples. The merge pays off in still or noisy parts.

A film may build its scene once, in `setup`. Such a World holds no authored order, so the merge numbers the triangles of each object as they are stored. The picture is the same as with a World for each frame.

The library of packages/oidn filters the average as well, when a film asks for it. The guides are then those of the frame itself.

## What a runner may ask

`tracecontrol` lets the runner of a film ask for more than the film says. `film` uses it for `--aov-dir`, `--aov` and the settings that `packages/filmswitch` lists. A painter calls the renderer by itself, so the wishes wait in host notes 128 to 159 and in the store of `host`. Without them, every picture stays as it is, bit for bit.

| Call | Use |
| --- | --- |
| `paint(ns)` | before each call of the painter. It ends an earlier stop |
| `bounces`, `denoise`, `adaptive`, `glossy`, `tree`, `asIs()` | override the plan of any film, with upstream's limits. `tree` is 0 for never, 1 for always and 2 for 16 lights and more |
| `resetTimes()`, `times()`, `stopTimes()` | nanoseconds for the plan, the paths, the merge, the denoiser and what lies over it |
| `rect(x, y, w, h, wide, high)` | trace only these pixels and leave the others alone |
| `object(id, pad, wide, high)` | the same for all that an object covers, and with `watch(true)` for where it was in the picture before |
| `look(true)`, `look(false)` | around all paintings of a picture that takes several, to find one part for all |
| `box()`, `fallback()`, `stale()` | what was traced, why it was the whole picture, and why pixels outside may be old. The reasons are upstream's. `scene_reveal` and `scene_film` are new |
| `steps(n)`, `finished()` | at most n samples a pixel, going on from the light of the step before. The last step is the normal picture, bit for bit |
| `stopped()` | a command waited on the line of `host.hostCallOn`, and the painting ended early |
| `tick(frame)`, `layers(passes)` | write auxiliary outputs of any film into `BLOODSHOT_AOV_DIR` |
| `whole()` | the next picture is a whole one |

- Rows ask for a waiting command every 32 pixels, and so do all other loops that share work between processes. The GPU asks between its tiles.
- A part gives the pixels of the whole picture, with the denoiser too. With `--gpu` a plain scene is drawn whole and only the part is taken.
- Steps start again from the first sample on the GPU, in a part, and where the light of a picture needs more than 40 million words. The pictures are the same.
- `traceregion` finds the part. It holds the boxes of objects, lights and materials of the picture before.
- Plain scenes write the first seven auxiliary outputs. The others need a scene of `worldwide`. A line on standard error says what is missing, if `BLOODSHOT_AOV` names it.
- With `--gpu`, without a denoiser, with `--temporal-merge`, with `tracetime` and under a wave, the outputs take a second film. Otherwise they come from the film of the picture.
- `tracetime` has no parts and no steps: it draws the whole picture at once. It stops early too. The first `record` of a painting has to be the frame itself, because that one writes the outputs.
- `traceaov.render` and `tracewide.shoot` have no parts and no steps either, and give the reason `scene_film`. `traceaov.render` writes the files of its film as ever, and those of `--aov-dir` as well. `shoot` leaves files to its caller.
- Between `look(true)` and `look(false)` every renderer stops after `prepare`, which checks the scene. Films stay dark and no file is written. `film` uses that for the check before a render.
- `--lint` sets host note 38 to the most samples of a pixel. `tracewide.hurried` applies it to films that expose on their own, and `traceaov.render` writes no files then.

Words of the plan, zero without a wish. All are for the renderer to set, not for a film:

| Word | Holds |
| --- | --- |
| 48 | the sample at which a pixel stops and keeps what it knows. Its state follows the film: 37 words in a plain one, 46 or, with layers, 86 in a wide one |
| 49 to 52 | left, top, width and height of the part |
| 53 to 55 | adaptive error, fewest samples and filter of a plain scene |
| 56 | how many lights are enough for a tree |

## Wide scenes on the GPU

With `--gpu`, `packages/gpuwide` draws scenes of `worldwide` with a translation of `tracewide.pixel` and all it calls. After a change there, run `python3 native/mac/shaders/translate.py` from the repository root and commit `wide.metal` with it. [gpuwide.md](gpuwide.md) has the details.

A renderer that knows plain scenes only can tell a scene of `worldwide` in three ways. Each one alone is enough:

- World word 13 is not 0. This covers all lights, objects, masks, domes, mists, panes, fires and materials.
- Plan word 11 is 1.
- The plan is 192 words long. A plain plan has the same length with 64 lights, so do not rely on this one alone.

## Functions

A scene is a draft, `d = vectors(worldwide.rows)`, that the functions below fill. `w = worldwide.build(mut d)` makes the World.

| Function | Use |
| --- | --- |
| `worldwide.surface(mut d, record)`, `texture(mut d, t)` | add a material or a texture |
| `worldwide.place(mut d, m, xf, look)`, `placePainted(..., paint, xf, look)` | a mesh that stays |
| `worldwide.placeMoving(mut d, open, close, xf, look)`, `placeSwept(mut d, open, points, xf, look)` | a mesh with a second shape at the end of the shutter. `points` is what `xpbdsolver.stepShutter` returns |
| `worldwide.store(mut d, m)`, `storeMoving`, `instance(mut d, id, xf, look)` | one mesh shown many times |
| `worldwide.moving(mut d, id, open, close, motion, look)` | an instance that moves: `Motion.Straight`, `Roll` or `Turn` |
| `worldwide.cloud(mut d, balls, xf, look)` | a sphere cloud of `meshops` |
| `worldwide.show(mut d, id, mask)` | which rays see it: `primary` 1, `shadow` 2, `indirect` 4 |
| `worldgroom.start`, `guide`, `press`, `show`; `worldrod.guide` | hair, and hair on simulated rods |
| `light.area`, `panel`, `silk`, `spot`, `sun`, `point`, `star` | lights. Each returns its number |
| `light.aimed`, `cone`, `round`, `picture`, `gloss`, `scatter`, `group`, `ignore`, `oneSided`, `photons`, `show`, `unblocking` | change a light by its number |
| `light.kelvin(degrees)`, `radianceAtAim`, `fluxToRadiance`, `beam` | numbers for lights |
| `lightdome.add(mut d, picture, sky)`, `studio()`, `day()` | a panorama around the scene |
| `lightday.load(path)`, `split(mut t)`, `shine(mut d, sun, strength)`, `exposure` | .hdr files and their sun |
| `lighties.load(path)`, `map(profile, w, h)` | profiles of real lamps |
| `tracemist.exclude(mut d, pose, half, feather)` | no mist in a turned box, up to 16 in one scene. `pyrofield.exclude` does it for smoke |
| `tracemist.add`, `tracepane.pane`, `tracepane.add`, `tracefire.add` | mists, panes, one fire |
| `tracewide.render(mut c, w, open, close, plan, jobs)` | draw a finished picture |
| `tracewide.over(..., plan, plate, jobs)` | the same over a picture behind the scene |
| `tracewide.shades(w)`, `overWith(..., plan, plate, table, jobs)` | keep the table of reflected light from picture to picture. It serves every World with the same strengths of anisotropy, and `covers(table, w)` tells |
| `tracewide.part(..., plan, area, jobs)` | only a part, bit for bit as in the whole picture |
| `tracewide.shoot(w, open, close, plan, plate, wide, high, jobs)`, `develop(mut c, film, plan, jobs)` | the raw film, and the denoiser |
| `tracetime.record`, `start`, `add`, `finish` | pictures that share the light of earlier frames |
| `tracewindow.open(radius, loops, frame, ns, fps, durationNs, cuts)`, `wants`, `raw`, `center`, `close`, `forget`, `merged` | frames that share their light, for the runner of a film |
| `traceaov.wanted`, `render`, `plate`, `save` | auxiliary outputs. `tracelayers` has the names, colors and files without a scene |
| `traceflat.canvas(c)`, `onto(mut c, flat, left, top, wide, high)`, `colors(mut c, flat)` | canvases with alpha, as `--transparent` makes them. Every function that paints a scene takes them. The scene is opaque, sky included, as upstream's `Scene3D` is |
| `tracecontrol` | switches, parts, steps, stops, times and outputs for the runner, see above |
| `tracereveal.wave(pass, center, radius)`, `render(mut c, w, open, close, plan, wave, jobs)`, `over(mut c, w, plan, film, wave, jobs)` | a wave that shows wires, clay, normals, albedo, roughness or depth |
| `tracecrew.open`, `count`, `row`, `close`, `gather` | share rows of any picture between processes |
| `camera.view(eye, target, degrees, focus, radius)`, `camera.roll(mut cam, degrees)` | a camera from an angle, and its bank |
| `worldwide.mark(mut d)`, `rewind(mut d, mark)` | take a draft back to an earlier state, so that a film stores its meshes once |
| `worldwide.card(mut d, id, duty, loss)`, `shell(mut d, id, thickness)` | make an object a card or a clear shell |
| `scene.scrim`, `scrimLight`, `bounce`, `shell`, `movingGlass` | scrims, bounce cards, optical shells and flying glass |
| `scene.highlight`, `highlightPose`, `project`, `hazeLight`, `softboxMap` | lamps placed by the highlight they make, projectors, and the soft edge of a softbox |
| `scene.ground`, `regolith`, `surveyed`, `detail`, `contactShadows`, `frame` | ground materials and settings of the plan |
| `scenemodel.look`, `place` | materials and scenes of `meshio` files |
| `scenerig.start`, `group`, `body`, `scatter`, `hang`, `scrim`, `bounce`, `shell`, `under`, `side`, `across`, `lifted` | build a machine of named parts |
| `scenerig.set`, `dim`, `shine`, `check`, `expose`, `problem`, `idOf`, `placeOf` | pose it and place it in a frame |
| `camerasupport.handheld`, `tripod`, `impulse`, `moved` | movements of a camera in a hand or on a tripod, and shocks |
| `cameraframe.reframe`, `pin`, `zoomTo`, `zoomed`, `bank`, `withUp`, `fromPose`, `include` | framing |
| `cameracrane.prime`, `over`, `ride`, `travel`, `spring` | a camera on a crane |
| `tracefire.append(mut d, fire)` | a ready fire or smoke of `tracesmoke`, up to 16 in one scene. A coupled one (head word 7) stands alone |
| `traceplan.problem(plan)`, `worldwide.volumeProblem(m)` | what is wrong with settings or smoke, or "" |
| `tracepick` | what one pixel shows and which light reaches it |

## Differences

- All numbers are doubles, and the random numbers differ, so noise differs from upstream. Tests compare means and limits.
- The coverage filter of the last denoiser pass is on by default with 0.62, as in `packages/trace`. Upstream's default is 0. Set `traceplan.coverage` to 0 for that.
- Clear glass in the denoiser. Its normal, depth, tint and id are those of the glass, as upstream, so they say nothing about the edges behind it.
  - Upstream's CPU reference leaves glass alone from the third pass on, but not in the last pass when the coverage filter is on. That pass then smears what is behind a pane, with five passes up to 32 pixels per side. Ours did the same in every film with glass, because the filter is on by default.
  - Upstream's Metal renderer, which draws its films, uses a footprint of 5 by 5 pixels there. It also gives brightness more weight on glass and weakens the second pass. Ours now does all three, on the CPU also for pictures traced by the GPU. The footprint is our `soften`, not Metal's newer `aperture_filter`.
  - The sky and lamps have no noise. From the third pass on they are left alone.
  - `tests/tracebars` holds coloured bars behind a pane: three pixels away from them the background is off by 0.2 levels of 255, before by 5.5.
- Photons come from spots only. Caustics of the sun exist only in upstream's Metal renderer.
- Reservoirs use at most four fields, chosen by the number of pixels.
- The caller keeps the records of earlier frames for `tracetime`. Upstream keeps a cache of its own. A scene with sphere clouds shares no light between frames. As upstream, frames also share none when the sky, dome, fog, air, probes, bounces or a material differ, so air that moves with time ends the shared light.
- A card that blocks only reflected rays, such as a scrim before a lamp, leaves the lamp its whole light, as in upstream's Metal renderer. Its CPU renderer loses the share that it gives to the reflected ray.
- Scrims are found by reflected rays only. Upstream's Metal renderer also samples them directly, which is less noisy.
- Lamps with a surface (panels, spots, stars) stop shadow rays of other lights, as in upstream. `light.unblocking` turns that off.
- `traceplan.edgeSamples` gives more samples to edges, bent mirrors, contact reflections and the lips of clear covers. Upstream has this only in Metal. Its CPU renderer ignores the setting outside of `history`.
- Samples that see only a mirror image in a glass surface mix neither the number nor the guides of a pixel, as upstream does. Highlights are also found through panes when `splitGlass` is on.
- An imported or painted map also colors the ink on a holdout.
- With depth of field the denoiser gains less at the default coverage filter: noise falls 7 times instead of 10.
- Walks through volumes draw other random numbers at null crossings. The means agree.
- Coupled smoke takes light only from the lamps and columns that `tracesmoke` got, not from the lights of the scene. Surfaces get its light only from bounced rays that cross it.
- The renders of coupled smoke differ in how exact they are. This is the mean of a picture of an evenly filled box of steam in the sun, from `tests/tracesteam.vel`:

  | Render | Mean | Against a random walk (0.0952) |
  | --- | --- | --- |
  | NullScatter | 0.0934 | 2 % darker, within its noise |
  | Hybrid | 0.1017 | 7 % brighter |
  | NeumannP1 | 0.1011 | 6 % brighter |

  In the middle of a thinner cube, Hybrid and NeumannP1 miss the walk by up to 17 %, depending on where the sun stands. Under an even white sky the steam of the impact should send back 0.43 of the light. NullScatter gives 0.43, Hybrid and NeumannP1 give 0.30. Take NullScatter where the light must be right.
- MipSH works only for recorded impacts and is about 3.5 times too bright there: 0.3235, where NullScatter gives 0.0908. An even sky (`tracesmoke.sky` with a horizon and no zenith) gives it no light at all. Only the zenith part of a sky lights it. Upstream marks its kernel `ae_impact_mip` as a diagnostic. `pyro.dust` and `pyro.fire` set MipSH, so a film with an impact should choose another render.
- Boxes without mist act on what the camera sees. Shafts of light still lose light in the whole mist, as in upstream. A box that moves ends the light that frames share. Upstream has these boxes only in Metal.
- A map of two channels in `material.normalMap` or `scene.detail` holds x and y of the normal over its z. `texture.toSlope` gives slopes, whose x has the other sign: use `texture.slopeToNormal` or `toNormal` for `normalMap`, and turn the sign for `detail`.
- `light.point` takes a softening of 0. Upstream asks for more than 0.
- The frames of a merge go through our own denoiser. Upstream allows the merge only with Intel's denoiser or none. The variances of the lobes are those of the average, where upstream keeps those of the frame. At 8 samples in the room our way is 8 to 13 % closer with three denoiser passes.
- The merge follows triangles instead of points in the frame of an object, and numbers are kept with 32 bits instead of 16.
- `filterGlossy` softens opaque surfaces only, as in upstream's Linux renderer. Its Metal renderer also softens clear glass.
- Between two poses the lamps of a rig stand still, as upstream's do.
- Stars are exact balls, not meshes. They light no fog and no shafts, and the tree of lights stays off with a star in the scene. A sample cap for matte surfaces does not apply then either.
- Shadows of the two-lobe scattering in hair and the pigment of single strands follow the Metal shaders, which have more than the CPU file.
- `traceaov.render` leaves out shafts and photons. Diffuse and specular are written without the denoiser too. The motion of a mesh that changes shape counts only its placement.
- The light of shafts is not part of the volume pass.
- Plain transforms may be smaller than upstream allows. Moving ones are refused at the same determinant, 1e-12.

## Requests

- None open. A film that renders with `tracewide` can keep its table of reflected light: see `overWith`.

## Language gaps

None beyond LANGUAGE_GAPS.md so far.


The seeded `solids` and `solids-lens` reference pictures explicitly request a fixed light distribution with `o[traceplan.treeFrom] = 0xFFFFFFFF`. This preserves their original random sample sequence and approved RGB values. Ordinary plans use local importance for small groups of lights.
