# vector2d

Paths, shapes, SVG, layers, effects and transitions, all on the CPU in linear light. Run `./velashot test draw shape`, then `svg layer`, then `effect transition`. `tests/effect.py` and `tests/layer.py` work out the pictures again from upstream's kernels, one pixel at a time.

## Coverage

| Upstream file | State | Notes |
| --- | --- | --- |
| geometry/svg: types, xml, scan, parse, path | partial | Everything `SvgDocument.parse` accepts by default. The `strict_project` profile is missing: it serves `project/text/svg_xml.blood` |
| geometry/svg: geometry | done | `svg.triangulate`, `svg.addMesh` |
| geometry/svg: svg_tests, svg_external_tests | done | |
| stage/shape: path, geometry | done | |
| stage/shape: round, trim, offset, parallel, parametric, sketch | done | |
| stage/shape: merge, merge_edges | done | |
| stage/layer/transform | partial | Poses, looks, blends, mattes and adjustment layers. Layer passes and node ranges are `stage.showPart`, `holds`, `layerOf` and `itemsOf`, over the list of a stage. Missing: a group of layers that shares one outer pose and blend. Only project files have those, and `projecthostgroup` reads them |
| stage/layer/lens_cards | done | The caller loads the pictures, see Differences |
| stage/effects: contract | done | The records, their limits and the stack |
| stage/effects: gaussian_blur, invert, chroma_key, luma_key, grade, hsl_secondary | done | |
| stage/effects: fractal_noise, turbulent_displace, project, matte_cleanup, glow, mask | done | |
| stage/effects: directional_blur, frame, drop_shadow, lut, film_grain, light_wrap | done | |
| stage/effects: surface_grid, surface_grid_tests | done | With cloth, folded sheets and prints, which upstream only has in Metal |
| stage/transitions: impulse, timing, transitions_shapes, transitions_tests | done | `spring01` is `reveal.spring`, `ease_quint_out` is `clock.quintOut` |
| stage/transitions: transitions_type | done | `stagerise.word` is the rising word as items of a stage, with the ghost masks and fades for the checks. `risingWord` paints it straight onto a canvas, where they would show nothing |
| host/tests: gpu_layer_tests, gpu_layer_matte_tests, gpu_surface_grid_tests, gpu_lens_cards_tests, filtered_geometry_tests | partial | Not the checks of lost encoders, rollbacks and canvas sessions, which Vela does not have |
| linux: layer.c, layer_blur.h, fx_banks.c, fx_*.h; mac: fx_surface, lens_cards | done | Written again in Vela |

`host/tests/masked_rise_band_tests.blood` is in the text package. `gpu_print_tests.blood` is about the film print of the camera, not about these prints.

### Speed

Milliseconds for one 1920x1080 frame, on one core of a busy machine.

| Work | ms |
| --- | --- |
| Full-screen layer: at rest, scaled, turned | 8, 21, 41 |
| The same with Multiply, Screen, SoftLight | 16, 26, 27 |
| 16 px blur alone, layer with a 16 px blur | 21, 32 |
| SVG with 600 curved paths (287 KB): parse, draw | 6, 113 |
| SVG of 3 KB: parse, draw | 0.1, 3 |
| Effects: invert, light wrap, mask with a hard edge | 3 to 5 |
| Effects: frame, cleanup, noise, blur, chroma key, luma key, grade, glow | 7 to 35 |
| Effects: drop shadow, secondary, grid, displace, grain, LUT, projection, soft mask | 40 to 78 |
| Streak of 120 px: across, down, diagonal | 30, 37, 597 |
| Cloth: plain, ink, embroidery, vinyl, foil | 230, 530, 740, 860, 910 |
| Lens card: develop and pupils (once for each picture), photograph | 81, 249, 290 |
| Flat crop of a 4K picture | 250 |

Slow enough to plan for: diagonal streaks, about 5 ms for each pixel of length, and full-frame cloths and lens cards. Lens cards were timed with a 1280x800 picture.

## Functions

`c` is a canvas or a plate. Lengths are points in `draw`, `shape`, `svg` and `transition`, and pixels of the plate in `effect`. Most records have a `default…()`.

### draw

`panel`, `disc` and `span` draw the same bits on a canvas as before. All functions now also write plates.

```vela
struct Stroke { width, cap, join, limit }        // line(width), roundLine(width)
enum Cap { Butt, Round, Square }   enum Join { Miter, Round, Bevel }   enum Spread { Pad, Repeat, Reflect }

solid(ink, alpha) -> u64[]                       // paints
linear(x0, y0, x1, y1, spread)   radial(x, y, r0, r1, spread)   sweep(x, y, start)
stop(mut paint, offset, ink, alpha)

fill(mut c, path, ink, alpha)                    fillPaint(mut c, path, paint, alpha)
stroke(mut c, path, style, ink, alpha)           dashed(mut c, path, style, dashes, phase, ink, alpha)
strokePaint(mut c, path, style, dashes, phase, paint, alpha)
strokeThrough(mut c, path, style, dashes, phase, a, b, c, d, e, f, paint, alpha)
clip(mut c, path, outside)                       // keeps the inside or the outside of a plate
```

### shape

```vela
pen = vector()
moveTo(mut pen, x, y)   lineTo   quadTo   cubicTo   close(mut pen)   append(mut pen, path, m)
finish(pen, evenOdd) -> path
identity() -> Affine   compose(outer, inner)   placed(x, y, scale, radians)   transform(path, m)
length(path)   area(path)   bounds(path) -> Box   placeAt(spans(path, true), distance) -> Place

round(path, radius)                              trim(path, start, end, offset, Trim)
offset(path, amount, draw.Join, limit)           merge(a, b, Merge, mut pen) -> Result
rectangle(cx, cy, w, h, roundness)   ellipse(cx, cy, w, h)   polystar(cx, cy, star(points, outer, inner))
sketchLine   sketchQuad   sketchArc   joinSketch(mut pen, x, y)   endSketch(mut pen)
```

### svg

```vela
doc = vector()   ids = stringVector()
parse(source, limits(), mut doc, mut ids) -> Result
render(mut c, doc, x, y, w, h, alpha)            renderPath(mut c, doc, i, view, alpha)
count(doc)   viewBox(doc)   path(doc, i)   place(doc, i)   fillOf   strokeOf   penOf   fit(doc, x, y, w, h)
pathData(s, most, coord, mut pen) -> Result
addMesh(doc, meshOptions(), solid: meshops.Extrude, mut verts, mut tris) -> Result
```

### layer

```vela
p = layer.like(c)                                // a clear plate, ready for `draw` and `font`
make(w, h, stageW, stageH)   erase(mut p)   duplicate(p)   opaque(c)
composite(mut c, p, map(pose), look)
compositeMatte(mut c, p, m, look, matte(c, mask, m, look), luma, invert)
adjust(mut c, filtered, look)                    blur(mut p, sigma, clamped)

rest()   about(x, y)   scaled(pose, s)   turned(pose, degrees)   moved(pose, dx, dy)   between(a, b, u)
plain()   faded(look, alpha)   blurred(look, px)   blended(look, Blend)

photo = develop(fromTexture(picture), lights, wholeCard(), feather)
soft = pupils(photo)
photograph(mut c, photo, soft, cardLens(), cardAt(x, y, z, scale), alpha, exposure) -> Result
crop(mut c, p, x, y, width, opacity) -> Result   inset(mut c, p, size, grey, opacity) -> Result
```

### effect

```vela
stack = vector()                                 // up to 16 effects, false when full
add(mut stack, fx) -> bool                       addMixed(mut stack, fx, mix) -> bool
run(mut p, stack) -> Result                      apply(mut p, fx) -> Result
runWith(mut p, stack, luts, grids, back, m) -> Result
bindLut(mut luts, slot, cube) -> Result

blurFx(radius, transparent)   invertFx()   streakFx(Streak)   glowFx(Glow, tint, alpha)
chromaKeyFx(screen, ChromaKey)   lumaKeyFx(LumaKey)   cleanupFx(Cleanup)   maskFx(Window, Edge)
gradeFx(Grade)   gradeWheelsFx(Grade, lift, gamma, gain)   secondaryFx(Range, LightRange, Shift)
lutFx(slot, strength, srgb)   grainFx(Grain, seed, frame)   lightWrapFx(LightWrap)
noiseFx(Field, amount)   displaceFx(Field, dx, dy, transparent)
projectFx(camera, matrix, source)   cornerPinFx(source, corners)
frameFx(box, Inset, ink, alpha)   dropShadowFx(DropShadow, ink, alpha)

surfaceGridFx(source, first, second, fraction)   surfaceCamera(mut fx, zoom, tx, ty)
finishPrint(mut fx, Finish, strength, light, scale)      // Plain, Ink, Embroidery, Vinyl, Foil
addGrid(mut grids, cols, rows, points) -> Result
addFolded(mut grids, cols, rows, points, depths) -> Result
addCloth(mut grids, Cloth, cols, rows, points, depths, axis, fields, fine, pairs) -> Result

glow(mut p, Glow, tint, strength)                // straight on a plate, like the ones in reveal
displace(mut p, scaleX, scaleY, z, seed, dx, dy)
soften(mut p, x, y, halfWidth, halfHeight, feather)
```

`grids.len` before an `add…` call is the offset that `surfaceGridFx` wants.

### transition

Times are nanoseconds, as in `clock`. `l` is a line from `reveal.line`.

```vela
impulse(t, at, Impulse) -> f64   recoil(t, at, points)   caretBreath(t, idle)   breathe(t, freeze, hold, points)
handoff(u, travel) -> Handoff   snapDevice(v, scale)   quantize(t, fps)   odometer(t, fps, start, ms, target)
caseRoll(mut c, d, before, after, suffix, x, y, pt, ink, alpha, u)
introRise(mut c, l, x, y, ink, alpha, u, lift) -> f64
risingWord(mut c, l, x, y, ink, alpha, background, start, t)   risingAt   risingSeated   risingDone
comets(mut c, box, Comets, core, halo)   drawStrike(mut c, strike(x0, x1, y, at), t, ink, alpha)
picture(mut c, plate, box, alpha)
```

## Differences

- **Everywhere:** doubles instead of half floats and 8-bit colors. Nothing is rounded or dithered between layers or effects.
- **svg:** caps, joins and miter limits are kept and drawn, upstream ignores them. Opacity multiplies for each path. A drawing command after `Z` starts a new contour. Art outside the view box is not clipped. As upstream, `defs` and gradients are refused.
- **layer blur:** from a sigma of 2.5 it works on a smaller picture. The error is at most 0.0009, and 0.0003 for a step through radii up to 250.
- **layer blends:** Normal does not clamp to 1 before the opacity, so a bright layer at half opacity gives 188 where upstream gives 124.
- **lens cards:** pictures are plates in memory, where upstream keeps a cache on disk. The film keeps the results of `develop` and `pupils`. Metal does not say how it filters, so this follows the text of `EXT_texture_filter_anisotropic` with 16 samples.
- **effects:** against the oracle most are exact to 1e-9. Worst cases: grade and sRGB tables 1.3e-6, frame and drop shadow 3.5e-4, grain 9.2e-4.
- **cloth:** checked against the text of the Metal shader, not against its pictures. Slopes are differences inside blocks of 2 x 2 pixels, which Metal leaves open.
- **comets:** each side is one joined stroke. Upstream strokes the pieces one by one, which doubles the light at the joints.
- **picture:** the exact mean of the 16 samples, also where the picture is not opaque.

## Requests

- **font:** `cast` can go, as `draw.span` writes plates.
- **ARCHITECTURE.md:** say that words 5 and 6 of a plate are its place, in pixels, in the frame it is a window of. `reveal`, `effect.noiseFx`, `displaceFx`, `grainFx` and `soften` use them. Add `shape`, `svg`, `layer`, `effect` and `transition` to the package tables.
- **project files:** the port of `project/text/svg_xml.blood` needs the strict SVG profile. It can go in front of `svg.parse`.

## Language gaps

These are not in `LANGUAGE_GAPS.md`.

```vela
if big { a = array(4) } else { a = array(0) }
print(text(a.len))                       // [unknown_name] undefined name 'a'
total = 1.0
    + 2.0                                // [syntax_error] Expected an expression, found '+'
fn slice(x: u64) -> u64 { return x }     // [reserved] 'slice' is a built-in function
fn main() -> Result { }                  // [entry] use fn main() with no parameters or return value
```

A buffer that depends on a condition needs its size in a number first. An expression goes over several lines only inside parentheses. A film that wants `?` needs a second function next to `main`.
