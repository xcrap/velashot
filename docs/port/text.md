# text

Fonts, type styles, animated text, reveals, counters and captions. Run `./velashot test font lettering typeset reveal caption`. The tests leave pictures in `.build/test/NAME/`.

## Coverage

Files are in `src/stage/text` unless a folder is given.

| Upstream file | State | Notes |
| --- | --- | --- |
| font_collection.blood | done | `font.faces`, `extract`, `openFace` |
| metrics.blood | done | Estimates and exact measuring in `typeset`. Both SF metrics and the face table use the advance of + for ×, ÷ and − |
| raster.blood | done | `typeset.block`, `measureBlock`, `label`, `sheet` |
| type_style.blood | done | Runs draw at once, so there are no glide slots for `loose` |
| text_animator_layout.blood | done | Outlines replace triangles, so the triangle limits are gone |
| text_animator_range.blood | done | `sweep` replaces the two timeline tracks. A seed gives upstream's order |
| text_animator.blood | done | |
| display_line.blood | done | |
| glyph_effects.blood | done | `typeset.compose` replaces the `GlyphEffect` list |
| odometer.blood | done | The caller mixes the flash color, see Functions |
| type_passes.blood | done | With its own glow and ripple, see Differences |
| reveal.blood, reveal_painters.blood | done | |
| captions.blood | done | WebVTT text escapes ampersands and angle brackets. The project SRT reader drops recognized style tags and ASS overrides, turns line breaks into newlines and keeps literal comparisons. A plate is a color, not a `Surface` |
| stage/draw.blood | done | `draw_masked_rise` and `draw_slot_roll` here. The rest is in `stage`, see [stage.md](stage.md) |
| stage/effects/glow.blood, turbulent_displace.blood | done | In `effect`, see [vector2d.md](vector2d.md). The type passes keep their own short versions: their ripple has one octave and a clear edge |
| captions_tests, captions_ext_tests, display_tests, font_collection_tests, metrics_tests, raster_tests, reveal_tests, settle_tests, type_style_tests | done | Checks of view nodes, draw bands and packed effect words became checks of pixels and geometry |
| host/tests/exact_advance_mono_tests.blood, masked_rise_band_tests.blood | done | |
| mac text files | done | `font` shapes most scripts. `native/mac/text.m` asks Core Text for the rest, see below |
| linux/text.c | not started | Vela films run on macOS. The scripts that `font` shapes itself need no Mac code |

What Core Text sets, when a line has it:

- The scripts of India, Khmer, Myanmar, Tibetan, Sinhala and Ethiopic, and Chinese, which macOS shows in PingFang.
- Fonts with cursive attachment, such as Nastaliq, or with Apple's `morx` and `kerx` tables. If Core Text places the glyphs of a run where `font` does, the run keeps the outlines of `font`.
- Fonts in a private format, and characters that only such a font has.
- Emoji. They draw in color, and turn, scale, fade, clip and reflect like letters. The largest pictures are 160 pixels.

`font` sets everything else, also tab stops, explicit bidirectional controls and all operators of CFF outlines.

Not covered:

- The variable file inside the system that holds the interface's PingFang can be used through a system font, but `font.open` refuses it. Core Text does not read it from memory.
- Explicit bidirectional controls keep Core Text's order. In 11 of 400 random lines full of them, kerning beside a control or a space at the line's end differed. The same test without controls gave the same glyphs and widths in all 400.
- DecoType Nastaleeq, one of macOS's two Nastaliq fonts, has ligatures for whole words. Glyphs and widths agree with Core Text, but a caret inside such a ligature can be a few points off. Noto Nastaliq agrees fully.
- In Zapfino, a space next to Hebrew from another font can be 2 points off at 21.
- Fonts with `COLR` or `SVG` pictures go through the same code as emoji but are not tested, as macOS comes with none.

`tests/font.py` compares more than 200 lines with Core Text: width, glyphs, places, carets, ink and heights. It also compares emoji with Core Graphics, pixel by pixel.

### How the bridge works

Core Text crashes in a process that was forked after using it, and films fork their workers. So the film never calls it. `text.m` starts the film's own program again with the argument `--vela-text-helper`, which runs before `main` and answers over a pipe. The film keeps every answer, and its forks inherit them. A fork that has a new question starts its own helper. A line that needs no Core Text starts nothing.

At 60 points on a 1080p canvas, a program's first Hindi or emoji line took about 10 ms more than a Latin one. After that a Latin line took 0.4 ms, a Hindi one 0.6 ms and three emoji 4 ms.

## Functions

`d` is always a font from `font.open`, `font.builtin` or `font.cover`. Lengths are points.

### font

```vela
font.builtin(slot) -> u8[]                       // Regular Medium Semibold Bold Mono Light TabularMono Italic BoldItalic Rounded Serif
font.cover(d, s) -> u8[]                         // d plus system fonts for the characters it lacks
font.covers(d, s) -> bool                        lacking(d, s, mut codes)   // outlines only
font.shows(d, s) -> bool                         // also with Core Text, so also emoji
font.family(a, b) -> u8[]                        withWeight(d, weight)  openFace(path, postScriptName)
font.shape(d, s, pt) -> u64[]                    // ligatures, marks, kerning, fallback, right to left
font.measure(d, s, pt)  caret(run, i)  metrics(d, pt)  ink(d, s, pt)
font.render(mut c, d, s, x, y, pt, ink, alpha)   // x, y is the top left of the line box
font.path(d, s, x, y, pt) -> u64[]               // a Path to fill, stroke or warp
```

`typeset` estimates accented Latin letters from their base glyphs and uses proportional widths for ligatures and common punctuation. Combining marks take no advance and retain kerning between the surrounding base letters. `tableCovers` still reports exact membership in the measured 99-glyph set.

`font.write` and `font.advance` keep their old results, without ligatures or fallback. With a font from `font.joined(d)` they join letters such as "fi" and do as `font.render` and `font.measure`. The stage joins them in every font of the film's own but one from `font.plain(d)`.

### lettering

```vela
lettering.bakeLine(mut store, d, s, sizePt) -> u64    // any script, the pixels of font.render
lettering.writeLine(mut c, book, line, pen, ink)      lineWidth(book, line, size, count)  lineLength(book, line)
```

### typeset

```vela
typeset.wrap(s, pt, face, limit) -> Extent            // estimate from upstream's advance tables
typeset.breaksOf(d, s, pt, limit, mut ends)           // exact lines as pairs of byte offsets
typeset.offsets(d, s, pt, mut out)  baselineIn(y, h, m)  strike(ink, x, pt, hang)  pairKern(d, a, b, pt)
typeset.style(size, face, color, alpha) -> Style      tracked(style, em)  line(mut c, d, s, x, y, style)

typeset.layout(d, s, style, line, ascent) -> u64[]    // one record per character, documented in the file
typeset.show(mut c, l, x, y)  outlines(l, x, y) -> Path  outlineOf(l, i) -> Path
typeset.block(d, s, style, line)  showBlock(mut c, l, x, y, align, color, alpha)  label(mut texture, ...)

typeset.select(mut ranges, basis, shape, start, end, offset, amount)   // then combine easeRange shuffle sweep
typeset.animate(mut stack, selectors)                 // then shift anchor resize turn fade spread recolor
typeset.perform(mut c, l, x, y, stack, ranges)        poses(l, stack, ranges, mut out) -> Result

typeset.display(d, s, look) -> u64[]                  // title type: squeeze, tracking, hanging edges
typeset.drawLine(mut c, l, spot, ink, top, poses)     rest(n)  compose(mut poses, i, pose)  delay(order, seed, i, n, gap)
```

### reveal

```vela
l = reveal.line(d, "Agile 2059", 30.0)
reveal.draw(mut c, l, place, ink, alpha, arrival, accent, t)     // t in ns
//   arrival: instant rollUp inkSweep letterRise kerningSnap springPop odometer    settled(arrival, n)
//   accent:  calm glint struck
reveal.riseThrough(mut c, l, x, y, ink, alpha, u, lift)          slotRoll(mut c, old, new, x, y, ink, alpha, u, travel)

// Display lines, in seconds. Each pose function returns a typeset.Pose to compose.
reveal.drawRise(mut c, l, spot, ink, top, rise, leave, since, exit)
reveal.landingPose  pushPose  scatterPose  typedPose  drawCaret  drawScramble  kick  flare
reveal.drawCounter(mut c, counter, reel, drum, numerals, before, after, gap, spot, ink, top, rim, time, carried)

// Passes. `w` is a layer plate that you drew on.
reveal.drawMirror(mut c, l, spot, ink, top, mirror, ripple)      drawReflected(mut c, w, horizon, cap, mirror, ripple)
reveal.drawHalated(mut c, w, halation, tint, strength, flare, opacity)     halateFrame(mut c, ...)
reveal.glow(mut plate, glow, tint, strength)
```

For an odometer flash `f`, pass `ink` mixed with the hot color by `f * 0.36` and `top` by `f * 0.5`.

On a 1080p canvas, halation took about 65 ms a frame, a rippled mirror 95 ms, a still one 25 ms and a rising line 15 ms. The machine was busy.

### caption

```vela
caption.cue(mut track, mut texts, start, end, s)      word(mut track, mut texts, start, end, s)
caption.srt(track, texts) -> string                   vtt(track, texts, words) -> string
caption.active(track, t) -> Active                    area(d, track, texts, t, look) -> Box
caption.show(mut c, d, track, texts, t, look)         styled(..., now, spoken, next, highlight, plate)
```

`area` is where to put glass or a drawing behind the text.

## Differences

- **Doubles.** Upstream computes in `f32`. Results agree within its test tolerances, not bit for bit.
- **Hashes.** `std.hash.mix64` is `num.mix64`. The random stagger order uses upstream's private `splitmix_hash`, which is not `mix64`: it is `num.hash(seed * 0x9E3779B97F4A7C15)`. `tests/typeset.py` checks both.
- **Positions.** Upstream snaps glyphs to 1/32 point and clamps coordinates at zero outside a bleed. The port does neither.
- **Exact widths.** Reveals and captions always measure with the font. Upstream can fall back to its estimate.
- **Panels.** Corners are round arcs, not squircles.
- **Passes that `effect` and `draw` have too.** `reveal.soften` calls `effect.soften`, which gives the same bits. `reveal` keeps three of its own, because the others do not. `effect.glow` differs by up to 3e-8 and takes two thirds of the time. `effect.displace` differs by up to 3e-14. Neither changed a byte of four 1080p pictures, but both would change an EXR file. `draw.panel` on a plate differs from `reveal.board` by up to 0.006 at round corners and at edges between pixels.
- **Passes.** Upstream calls a closure once for each layer. Here you draw on a plate once and the pass uses it as often as it needs.
- **Rounded and Serif.** The slots open the fonts that upstream means to open.
- **Fonts.** `builtin` and `cover` read the fonts of macOS. Pictures with them can change with the system.
- **Emoji.** They are sampled in linear light from the largest picture, at any place. Core Graphics snaps them to whole pixels and picks one of nine sizes, so small ones differ a little and would jitter in motion. `font.path` and `typeset.outlines` skip them. Upstream's animator refuses a line with one.
- **Carets.** A place inside what Core Text counts as one character moves to its start, as in upstream's `text_metrics_mac.m`. Upstream's animator does not do that, and can get a place at zero there.
- **Faded letters that join.** Arabic, Indic and similar letters at less than full strength fill as one shape in `render`, `writeLine`, `show`, `showBlock` and the reveals, so no seams show. `drawLine` and `perform` pose each letter and blend each one, as upstream does.
- **CFF `random`.** It always gives one half, as every frame has to look the same.

## Requests

- **native:** none. `build.sh` finds `native/mac/text.m` by itself.

## Language gaps

These are not in `LANGUAGE_GAPS.md`.

```vela
print(t[0].len)                          // [syntax_error] Vela reads .len from a named value. Assign the part before it to a local first
for v in [1, 2] { }                      // [invalid_loop] Expected an array name or a start..end range
match n { 1 { } }                        // [syntax_error] Expected a name, found '1'
p.x = 1.0                                // [read_only] struct parameters are read-only, assign a local copy first
void = 2                                 // [syntax_error] Expected a name, found 'void'
```

`in` gives the last message too. It does not say that the word is reserved.
