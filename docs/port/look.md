# look

Film looks, lenses, and stamps. Run `VELASHOT_TEST_JOBS=2 ./velashot test grade gradelook gradetone gradebloom gradegrain gradeaperture gradeprint gradelens gradefilm stamp stampink stampgfx stampstorm stampwave stampglitch stampcloud published`, which takes about 30 seconds. No single test takes more than 10.

## Coverage

| Upstream file | State | Notes |
| --- | --- | --- |
| shading/grade/cinema.blood | done | The record, presets, `lerp` and `gpu_params` are in `gradelook` |
| shading/grade/cinema_stocks.blood | done | In `gradelook` |
| shading/grade/cinema_math.blood | done | In `gradetone`, forward and inverse |
| shading/grade/cinema_agx_ocio.blood | done | In `gradetone` |
| shading/grade/cinema_math_tests.blood | done | |
| shading/grade/pass_reveal3d.blood | not started | It composites passes from the tracer's surface data, so it belongs with the tracer |
| host/capture/cinema_packet.blood | done | In `gradelook.params` |
| linux/bloom.c, bloom.h | done | In `gradebloom`, with the Gaussians and the pyramid |
| linux/negative.c, negative.h | done | In `gradefilm` |
| linux/optics.h | done | In `gradefilm`, `gradetone` and `gradegrain` |
| linux/print_optics.h | done | In `gradeprint` |
| linux/aperture.c | done | In `gradeaperture` |
| linux/linear_optical.c, linear_optical.h | done | `gradelens.scatter`. The macro lens is `gradelens.film` |
| linux/fx_banks.c | done | LUT banks are `color.cube` with `gradefilm.lut` or `effect.bindLut`. Uploads to the GPU have no counterpart |
| linux/water.h | done | In `stampink` |
| linux/stamps.c | done | In `stamp`. The slice of the shutter (`bloodshot_shutter_step_slice`) belongs to `film` |
| linux/custom.c, linux/stamp/ | partial | The grids of `volume.c` are in `stampcloud`. The rest compiles and runs Metal text through WebGPU, which callbacks replace |
| mac/shaders/bloom, bloom_optics, cinema, cinema_print, hdr_film, linear_optical | done | Where Metal and Linux differ, see Differences |
| mac/shaders/hdr_exposure.metal.inc | partial | The diaphragm is in `gradeaperture`. `integrate`, which adds up shutter samples, belongs to `film` |
| mac/shaders/shader_stamps_local, shader_ink_local | done | In `stamp` and `stampink` |
| shading/stamps/shader.blood | done | The stamps are functions of `stamp`. The packed list of 256 rectangles is left out |
| shading/stamps/surface.blood | done | In `stamp.surface` |
| shading/stamps/ink_water.blood | done | In `stampink.water` |
| shading/stamps/shader_registry.blood | partial | `ink_trail` and `linear_mask` are in `stampink`. Metal text is replaced by callbacks |
| shading/stamps/shader_gfx.blood | done | In `stampgfx` |
| shading/stamps/shader_storm.blood | done | In `stampstorm` |
| shading/stamps/shader_wave.blood | done | In `stampwave` |
| shading/stamps/shader_glitch.blood | done | In `stampglitch` |
| shading/stamps/shader_cumulus.blood | done | In `stampcloud` |
| shading/stamps/shader_table.blood | not started | It registers Metal text at run time. Pass a callback instead |
| shading/stamps/field.blood | not started | It bakes fields with Metal text for later stamps. Fill a buffer in Vela and pass it as `params` |

Upstream's numbers in the tests of these files and in `host/tests/gpu_ink_tests`, `gpu_custom_tests`, `gpu_gfx_tests`, `gpu_wave_tests`, `gpu_stamp_pass_tests` and `gpu_shader_tests` are ported, except the checks of packing, compiling, registering and lost GPU encoders, and those of the shutter's sums, which belong to `film`.

`packages/grade/grade.vel` is unchanged.

## Functions

Pictures are canvases (three doubles a pixel) or plates (four, premultiplied). All stamps take both. Rectangles and lengths are points, colors are linear `color.Rgb`, and `alpha` below 0.004 draws nothing.

### Looks

```vela
look = gradelook.film35()
gradelook.put(mut look, gradelook.vignette, 0.2)
gradelook.grainFrame(mut look, frame, 0)
gradefilm.develop(mut c, look)
```

A look is a `u64[]` of 64 words named in `gradelook`, one for every field of CinemaGrade with its default.

| Function | Does |
| --- | --- |
| `gradelook.spec()`, `copy(g)`, `put(mut g, word, x)`, `putFour(...)`, `real(g, word)` | make, write and read a look |
| `gradelook.preset(name)`, `names(mut list)`, `known(name)` | the 14 named looks, also as `appleDark()`, `studioNeutral()`, `crimsonHalation()`, `neonDark()`, `crimsonCinema()`, `editorialPrint()`, `film35()`, `kodak5219()`, `kodak5247()`, `kodak2383Warm()`, `kodak2383Cool()`, `super16()`, `cleanDigital()` |
| `gradelook.ambient(mut g, paint, strength, u, v)`, `grainFrame(mut g, frame, loop)` | the ambient pool, and the seed of a frame |
| `gradelook.blend(a, b, u)`, `enabled(g)`, `params(g, height)` | between two looks, whether it does anything, the clamped numbers |
| `gradefilm.develop(mut c, look)` | scene-linear light through lens, negative and print |
| `gradefilm.developWith(mut c, look, titles, stars)` | the same with titles laid over the print, and star energies |
| `gradefilm.display(mut c, look)` | finishes a picture that is already in display light |
| `gradefilm.matrix(mut c, m)`, `curve(mut c, nodes, coded)`, `lut(mut c, cube, strength, coded)` | white balance, curves and LUT cubes made with `color` |
| `gradetone.ocio(c, slope)`, `ocioInverse(c, contrast)`, `agxInverse(c, slope)` | Blender's exact AgX and the inverses |
| `gradetone.forward(look, scene, exposure, u, v, aspect, plate)`, `backward(...)`, `nonlocal(look)` | one color through the look and back, and what stops that |
| `gradebloom.glow(src, from, w, h, p, linear)`, `add`, `soften(mut c, sigma)`, `veil(mut c, fraction, wing, core)` | bloom and halation, a blur, the veil of a lens |
| `gradeaperture.stop(c, p, stars)`, `flare(mut c, s, p, bend)` | iris, spikes, ghosts and glints |
| `gradeprint.expose(mut c, p)`, `prism(mut c, reach)` | print optics: eight wavelengths, halation at three depths, diffraction |
| `gradelens.identity()`, `put`, `resolved`, `blend`, `project`, `unproject`, `cover`, `confusion`, `film(mut c, pose)` | the macro lens: a tilted sheet with bokeh |
| `gradelens.scatter(mut c, strength, spread, threshold, knee, r, g, b)` | the optical glow of a plate |

### Stamps

| Function | Does |
| --- | --- |
| `stamp.surface(mut c, r, s, style, tint, alpha, under)` | a card of `Glass`, `Graphite` or `Brushed`. Start with `card(radius)`, then `lifted`, `rimmed`, `zoomed` |
| `stamp.beam(mut c, r, b, tint, time, alpha)` | OpticalBeam. `field(x, axis, length, reach)` makes the rectangle and `ray(head, energy)` the beam |
| `stamp.hatch(mut c, r, s, ink, alpha)` | HatchSpan. Start with `lines(reveal)` |
| `stamp.bar(mut c, r, b, ink, time, alpha)` | CausticBar in ink `Classic`, `Sheet` or `Solid`. Start with `plain(frac, energy, seed, hatch)` |
| `stamp.drop(mut c, r, ink, heat, time, alpha)` | CausticDrop |
| `stampink.water(mut c, r, w, ground, pulses, time, alpha, phase)` | InkWater. Start with `still()` or `from(x, y)`, then `emerged`, `boosted`, `stirred`, `scaled`, `looped`. `pulses()` and `pulse(mut p, slot, x, y, age, strength)` make waves, `bloom(seconds)` the timing |
| `stampink.trail(mut c, r, t, ink, seed, time, alpha)`, `window(mut c, r, w, ground, alpha)` | ink along a curve, and a soft window for rolling figures |
| `stampgfx.orb`, `comet`, `aimed`, `shockwave`, `flare` | four optical stamps. Start with `ball(glow)` and `wake(energy)` |
| `stampstorm.rain(mut c, r, s, time, alpha)`, `lightning(mut c, r, b, alpha)` | start with `shower(intensity)` and `strike(origin, flash, age)` |
| `stampwave.frosted(mut c, r, w, g, tint, time, alpha)`, `bend(mut c, r, w, alpha)` | a wave of glass over a finished screen, and one that only bends linear light. Start with `ring(x, y, radius, strength)` and `pane(light)` |
| `stampglitch.codec(mut c, r, p, seed, alpha)` | a broken video stream. Start with `clean()`, `hit(k)` or `off(k)` |
| `stampcloud.bank(sky, time, detail)`, `clouds(mut c, r, bank, eye, shown, alpha)` | cumulus. Keep a bank for as long as the wind can stand still. `detail` 2, 4 or 8 divides the grid for a draft |

### Stamps of your own

```vela
stamp.pixels(mut c, r, params, shader: fn(Spot, Paint, u64[]) -> Paint)
stamp.rows(mut c, r, params, shader: fn(mut u64[], Strip, u64[]))
stamp.rowsFrom(mut c, r, params, shader: fn(mut u64[], u64[], Strip, u64[]))
```

`pixels` calls back for each pixel with its place and its color. `rows` calls back for each row and lets the function write it. `rowsFrom` adds a copy of the frame from before the stamp, like upstream's `buffer(2)`. `params` holds any number of words instead of 16 floats. Upstream compiles Metal text at run time and runs it on the GPU. Vela cannot, so these are ordinary functions, compiled with the film, on one CPU thread and in linear doubles.

## Time

Milliseconds for one 1920 by 1080 frame, on one thread of a machine that was also busy with other work.

| Look | `develop` | `display` | Look | `develop` | `display` |
| --- | --- | --- | --- | --- | --- |
| none | 52 | 0 | kodak_5219_35mm | 545 | 175 |
| apple_dark | 206 | 115 | kodak_5247_1980 | 559 | 169 |
| studio_neutral | 95 | 55 | kodak_2383_warm | 651 | 236 |
| crimson_halation | 205 | 112 | kodak_2383_cool | 665 | 213 |
| neon_dark | 237 | 133 | super16_grain | 776 | 194 |
| crimson_cinema | 234 | 135 | film_35mm | 436 | 111 |
| editorial_print | 177 | 83 | clean_digital | 91 | 0 |

| Pass | ms | Pass | ms |
| --- | --- | --- | --- |
| Tone curve | 47 | Grain: silver, dye clouds | 33, 100 |
| Tone curve, exact OCIO | 115 | Printed sheet | 89 |
| Bloom: pyramid, Gaussians | 38, 32 | Iris spikes and ghosts: one lamp, 5,184 glints | 197, 56 |
| Veil of a lens | 210 | Prism | 124 |
| Optical glow | 61 | Halation at three depths | 140 |
| Macro lens: flat, with bokeh | 35, 293 | Diffraction: one lamp, 5,184 glints | 25, 1149 |

| Stamp | Size in points of 960 by 540 | ms |
| --- | --- | --- |
| Bar, hatch | 700 by 14, 400 by 46 | 11, 6 |
| Drop: classic, solid | 230 by 300 | 91, 21 |
| Card: graphite, brushed | 500 by 300 | 81, 91 |
| Beam | 812 by 240 | 89 |
| Ink water: still, with a pulse | full | 633, 783 |
| Ink trail, window | full, 60 by 120 | 25, 3 |
| Orb, comet | 300 by 300, 760 by 120 | 32, 51 |
| Shock wave, flare | 500 by 500, full | 125, 294 |
| Rain, lightning | full | 36, 212 |
| Bending wave, frosted wave | full | 193, 1747 |
| Codec at full strength, tube | full | 492, 135 |
| Cumulus: grid, then view | full | 1481, 8651 |
| Your own: `pixels`, `rows` | full, a trivial function | 14, 1 |

Ink water, the frosted wave and the clouds are too slow for eight samples a frame. Draw them once, on a smaller canvas, or keep the result.

## Differences

- **No fields for white balance, saturation or split tone.** CinemaGrade has none upstream either. It has exposure, contrast, dye saturation, and tints of the shadows and lights. For the rest, use `gradefilm.matrix`, `curve` and `lut`, or the wheels of `effect`.
- **No 8-bit dither in the grade.** Results stay linear doubles. The surface, beam, hatch, ink water and frosted wave keep theirs, about one code strong.
- **Tables stand in for some powers.** Against a Python evaluation of upstream's formulas the largest gaps are 3.5e-5 for the loss of sharpness, 3e-5 for the dye clouds and 2.3e-5 for the dither of a beam. Most others are below 1e-6.
- **Light above white survives a stamp that adds light.** Upstream clamps its 8-bit frame. The frosted wave and the codec still clamp the pixels they touch.
- **Metal and Linux differ upstream.** On a linear plate this port follows Metal for the camera, the sensor and grain after the print, and the Linux Gaussians for bloom without the pyramid.
- **The prism skips layers below 1e-5 of the light.**
- **Star energies are a separate plane**, not the alpha of the plate. Titles are laid over after the print. The option `split_lens_layers` is left out.
- **Stamps run in the order you call them**, without upstream's limit of 256.
- **Ink water goes under a plate's content.** A canvas is opaque, so draw the water first there.
- **The noise of the ink trail** comes from a sine whose last digits differ between GPUs. Its pattern is as random as upstream's, not the same.
- **Rain is printed needle by needle**, not asked pixel by pixel. The picture is the same.
- **The linear wave bends coverage too** on a plate. Upstream writes an opaque pixel.
- **The cloud skips empty blocks** and keeps doubles where upstream rounds to half floats.

## Requests

- **film or layer:** a way to run a stamp or a look over rows in several workers. Every kernel here writes rows on its own, so the split is safe apart from the blurs.
- **tracer:** the surface data for `pass_reveal3d.blood`, or its port next to the tracer.

## Language gaps

None beyond LANGUAGE_GAPS.md. Building a long string with `line = line + ...` takes quadratic time: a line of 3 MB took 5 seconds, so the tests print a line per row.
