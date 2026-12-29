# stage

The 2D stage, its camera and lens, the screen kit, compositions and the CPU tracker. Run `VELASHOT_TEST_JOBS=2 ./velashot test stage stagepaint stagetrunk stagesketch stageperformer stageparticle stagepuppet stagerich stagerise stagegrade stagespecs stagecamera stagelens stagegroup stagelayout stagejoined stageflight stagelint kit kitaudio kitchart kitnote kittoken kitcode comp track2d`, which takes about a minute. `stagespecs` holds tests of upstream that belong to no package of their own. The test of `kit` also covers `kitcursor`, `kitmac`, `kitmenu` and `kitterm`. `stagelint` runs the film below and [release_day.vel](../../release_day.vel) through `--lint`.

A titled card with a shadow, a picture, a line that rises into place and a camera move:

```vela
import clock
import film
import seq
import stage
import stagecamera
import stagetrunk

const PHOTO = 32
const CAMERA = 33

fn controls(mut knobs: dict, mut notes: stringVector) {}

fn assets() -> u8[] { return heap(0) }

fn setup(knobs: dict, asset: u8[]) -> u64[] {
    b = vector()
    stagetrunk.begin(mut b)
    stagetrunk.addFaces(mut b, "")
    stagetrunk.addImage(mut b, "photo.png")
    script = vector()
    seq.begin(mut script)
    cam = stagecamera.make(mut script, 960.0, 540.0)
    stagecamera.pushIn(mut script, cam, clock.ms(1500), 480.0, 262.0, 1.3, clock.ms(900))
    stagecamera.reset(mut script, cam, clock.ms(4000), clock.ms(900))
    stagecamera.keep(mut b, cam, script)
    return stagetrunk.pack(b)
}

fn draw(rig: u64[], asset: u8[], shot: film.Shot, mut c: u64[]) {
    s = vector()
    stage.begin(mut s, c, shot.ns)
    stage.fill(mut s, stage.ink(226, 231, 242, 1.0))
    stagecamera.roll(mut s, rig, CAMERA, 60)
    stage.card(mut s, stage.rect(250.0, 90.0, 460.0, 340.0), 24.0, stage.ink(255, 255, 255, 1.0), 0.4)
    stage.image(mut s, PHOTO, stage.rect(270.0, 110.0, 420.0, 200.0), 1.0)
    // The camera holds type to whole pixels while it rests. A line that moves lets go.
    stage.loosen(mut s, 1.0)
    title = stage.style(30.0, stage.SEMIBOLD, stage.ink(24, 26, 36, 1.0))
    stage.rise(mut s, "Harbor at dawn", 270.0, 330.0, title, clock.cubicOut(clock.ramp(shot.ns, clock.ms(300), clock.ms(500))), 26.0)
    stage.show(mut c, s, rig)
}

fn finish(rig: u64[], mut c: u64[]) {}

fn sound(knobs: dict) -> u64[] { return array(0) }

fn main() { film.run("Card", clock.ms(6000), 60, 1, controls, assets, setup, draw, finish, sound) }
```

A frame is a list `s` that is filled in the order of painting and shown at the end. The list knows its time and holds no state from the frame before. `rig` is the trunk: the faces, pictures, drawings, movies and timelines that `setup` packed. Faces take slots 0 to 31, and everything else is numbered from 32 in the order it was added. The `add` functions return the slot.

[release_day.vel](../../release_day.vel) is the film to copy for screens: a code window, a terminal, a dialog with a pointer and a chart, with nothing for `--lint` to report.

## Coverage

All paths are under `src/stage`.

| Upstream file | State | Notes |
| --- | --- | --- |
| stage_specs.blood | done | Specs are function arguments and small structs. `Prop`, `RectProp` and `ColorProp` are in `seq`, `SharedSheet` in `seqreel`. `RectProp.loose` is the largest `seq.trackLoose` of the four tracks |
| stage_specs_tests.blood | done | `tests/stagespecs.vel`: what a frame leaves in the list, the boxes and clips of its lines at the edges of the frame, and letters that hang below the line. Without counterpart: packed GPU buffers, defaults of struct fields, and boxes that grow to the advance or height that a host font reports, because here the width comes from one table and no box cuts a line |
| frame.blood | done | Layers, mattes, effects, adjustments, tags, subjects and limits are in `stage`. `set_cinema_grade` is `stagegrade` |
| draw.blood | done | In `stage` |
| eval.blood, eval_tests.blood | done | `stage.show`, `base` and `top`. One pass at a time is `stage.showPart`. The count of allocations has no counterpart. The numbers are checked on pixels |
| layer/transform.blood | done | Poses, looks and maps are `layer`, a layer of a frame is `stage.layerBegin`, and groups are `stage.groupBegin` and `groupWhole`, with the rules of project/host/project_group.blood. The packed blocks for the graphics chip have no counterpart |
| overlay.blood | done | Callouts and the vignette |
| bleed.blood | done | |
| glide.blood | done | Text stands at its exact place, so the cache of 24 probes is not needed. See Differences |
| glide_rate_tests.blood | done | Both tests are in `tests/stagespecs.vel`, over `seq.trackLoose` and `motiontime` |
| camera_tests.blood | done | |
| sketch.blood, sketch_path.blood | done | Single strokes in `stage`, paths with fillets, hexagons, ripples and arrow heads in `stagesketch` |
| svg.blood, svg_tests.blood, svg_ext_tests.blood | done | `stagetrunk.addSvg` and `stage.drawing` |
| text_animator.blood | done | `stage.perform`, `performAlong` and `performPosed` over `typeset` |
| rich_line.blood | done | `stagerich` |
| particles_draw.blood | done | `stageparticle` |
| performer.blood | done | `stageperformer` |
| puppet.blood | done | `stagepuppet` over `rigpuppet` |
| video.blood | done | `stagetrunk.addMovie` and `stage.movie` over `videoin` |
| exr_plate.blood | done | `mediaexr` reads the frames and `mediastream` draws the picture of a running Blender, see [native](native.md). A rendered picture can go into the trunk with `addPlate` |
| plate_ground.blood | done | `stage.ground` records it, and `--lint` reads it |
| camera/rig2d.blood, rig2d_tests.blood | done | `stagecamera` |
| camera/lens.blood, lens_shot.blood | done | `stagelens`, with the pixels of `mac/lens_mac.m` |
| kit/palette.blood | done | `kit` |
| kit/cursor.blood | done | `kitcursor` |
| kit/macos.blood, macos_tests.blood | done | `kitmac` |
| kit/menus.blood | done | `kitmenu` |
| kit/terminal.blood | done | `kitterm`, and the typing in `kit` |
| kit/audio_draw.blood | done | `kitaudio` |
| kit/charts.blood | done | `kitchart` |
| kit/annotate.blood | done | `kitnote` |
| kit/token_stream.blood, explainer.blood, explainer_tests.blood | done | `kittoken`, and CodeDiff in `kitcode` |
| pkg/ui of Blood: slab/slab.blood, slab/layout.blood, slab/fenwick.blood, the building half of view.blood, text/soft_breaks.blood | done | `stagelayout`, with the numbers of slab_layout_tests.blood. See [stagelayout](#stagelayout-boxes-that-lay-themselves-out) for what a window needs and a film does not |
| comp/rate.blood, stack.blood, world.blood, plan.blood, plan_tests.blood | done | `comp` |
| tracking/pyramid, klt, corners, support, estimate, anchor | done | `track2d` |

Upstream has no phone and no button of its own. Its buttons are part of the dialog and the comment card, and so they are here.

## Functions

Lengths are points of a stage 960 wide. Times are nanoseconds. Colors are `stage.ink(r, g, b, alpha)` from sRGB bytes, or `stage.tone(rgb, alpha)` from linear light.

### stagetrunk: what setup packs

```vela
begin(mut b)   pack(b) -> u64[]
addFaces(mut b, extra)   addFace(mut b, face, extra)   addFont(mut b, bytes, extra) -> slot
addImage(mut b, path)   addSymbol(mut b, name, points, weight, scale)   addTexture(mut b, t)   addPlate(mut b, canvas) -> slot
addSvg(mut b, source) -> Result<u64>   addMovie(mut b, path)   addWords(mut b, words)   addList(mut b, list) -> slot
sizeOf(trunk, slot) -> Size   list(trunk, slot, mut out)   find(trunk, slot, kind) -> u64
```

`extra` names characters besides ASCII and common signs.

#### Letters that join

In many fonts "fi" and "fl" are one glyph. The stage sets them so in every font of the film's own, as Core Text does and with it Bloodshot on a Mac:

```vela
face = font.openWeight("fonts/WakaSans.ttf", 540.0)
letters = stagetrunk.addFont(mut b, face, "")
```

`font.plain` keeps every letter single:

```vela
single = font.plain(face)
letters = stagetrunk.addFont(mut b, single, "")
```

- `font.write` and `font.advance`, outside the stage, keep letters single. With a font from `font.joined` they join them too, and then do the same as `font.render` and `font.measure`.
- The system faces have nothing to join. Anton has ff, fi, fl, ffi and ffl, WakaSans has fi and fl, and IBM Plex Mono has none.
- A style with tracking keeps its letters apart, as in Core Text. Three letters are found if two of them join as well.
- `stagerise` and `stagetrunk.lineUp` give every character its share of a joined letter.
- The film's own font also has the kerning of older fonts, such as Helvetica, unless it is plain. "AVATAR To" is 8 % narrower with it.
- `addFont` takes 20 to 80 ms longer than with a plain font, once in `setup`.
- The colon in "10:42" stands higher than the one in "at: 10", as in Core Text, also with tracking. Each face says itself between which characters: SF between figures and capitals, Serif between figures only, Mono nowhere. In the tabular face all signs stand at the height of capitals.

`stagetrunk.width(rig, letters, words, points, track)` is the true width of a line. `stage.width`, and with it `writeCentered` and `writeRight`, count with upstream's table of the system faces. For a film's own font that is a guess, so center its lines with `stagetrunk.width`.

### stage: a frame

```vela
begin(mut s, c, ns)   beginSized(mut s, width, height, wide, high, ns)   show(mut c, s, trunk)
base(mut c, s, trunk)   top(mut c, s, trunk)   check(s)   dropped(s)   trouble(s)
backdrop(mut s)   front(mut s)   overlay(mut s)
mask(mut s, r, radius) -> item   clipTo(mut s, item)   unclip(mut s)   bleedBegin(mut s)   bleedEnd(mut s)

rect(x, y, w, h)   whole(s)   inset(r, by)   scaled(r, x, y, k)   cover(size, r)   contain(size, r)
fill(mut s, ink)   panel(mut s, r, radius, ink)   card(mut s, r, radius, ink, shade)   pill(mut s, r, ink)   dot(mut s, x, y, radius, ink)
box(mut s, r, corners, radius, ink)   border(mut s, width, ink)   shadow(mut s, blur, dy, alpha)
gradient(mut s, r, radius, from, to, down)   glow(mut s, r, ink, spread)

style(size, face, ink)   width(words, st)   lineHeight(size)   write(mut s, words, x, y, st)
writeIn(mut s, words, x, y, h, st)   writeCentered(mut s, words, r, st)   writeRight(mut s, words, edge, y, h, st)
rise(mut s, words, x, y, st, u, lift)   roll(mut s, old, new, x, y, was, st, u, travel)   loosen(mut s, loose)
perform(mut s, line, x, y, stack, ranges)   performAlong(..., spans, origin)   performPosed(mut s, line, x, y, pose)

pen(width)   butt(p)   trimmed(p, from, to)   comet(p, from, to, feather)   dashes(p, period, duty)
line, curve, arc(mut s, ..., pen, ink)   triangle, quad, polygon   path(mut s, path, ink)   trace(mut s, path, stroke, ink)

image(mut s, slot, r, alpha)   drawing(mut s, slot, r, alpha)   movie(mut s, slot, ns, r, alpha)   tint(mut s, ink)
layerBegin(mut s, pose, look)   layerMapped(mut s, affine, look)   layerShaped(mut s, pose, basis, look)   layerEnd(mut s)
groupBegin(mut s, pose)   groupMapped(mut s, affine)   groupWhole(mut s, pose, look)   groupClip(mut s, r, radius)   groupEnd(mut s)
matteSave(mut s, name)   matteUse(mut s, name, luma, invert)
filter(mut s, fx)   filterMixed(mut s, fx, mix)   adjust(mut s, stack, opacity)   tables(mut s, slot)   grids(mut s, slot)
surface, causticBar, causticDrop, beam, hatch, inkWater

callTo(mut s, item, edge, label, detail, accent, callout())   callAt(mut s, x, y, ...)
camera(mut s, x, y, zoom)   filmed(s, x, y)   seen(s, item) -> Rect   last(s) -> item   tag(mut s, name, r)   ground(mut s, r, ink)
name(mut s, key)   keyOf(s, item)   subject(s, name, cam, points)
layerOf(s, item) -> item   itemsOf(s, layer) -> Range   holds(s, part, n, item)   showPart(mut c, s, trunk, part, n)
```

`border`, `shadow` and `tint` change the shape before them. A layer uses `layer.Pose` and `layer.Look`. Every other stamp of `stamp*` can be drawn on the canvas between `base` and `top`.

A frame that asks for too much stops the film with a message such as `stage: at 1.5 s the frame has 65 pictures, but a frame holds 64`. The limits are upstream's: 4,096 quads, triangles and strokes each, 96 backdrop shapes, 1,024 lights, 64 pictures, movies, clipped lines and layers each, 256 bled items, 64 emitters with 1,048,576 particles, 65,536 vertices, 131,072 faces and 256 rectangles of stamps.

`name` gives the thing drawn last a number that stays the same from frame to frame, so that checks can follow it. `subject` marks points of a 3D scene for `--scout`, as `film.subject` does. `showPart` paints `Part.Base`, or `Part.Layer` number n as it was declared, without its pose and look. With `--dump-layout` or `--lint`, `show` and `stagelens.show` hand their list to the runner and paint nothing.

A look for the whole film, set in the painter and applied after the lens, the layers and the shutter:

```vela
look = gradelook.appleDark()
stagegrade.set(mut s, look)                                      // in the painter, before stage.show
fn finish(rig: u64[], mut c: u64[]) { stagegrade.display(film.jobs(), mut c) }     // develop for linear light
```

#### Groups of layers

A group gives everything until its `groupEnd` one more pose, on top of the poses of its layers. Groups nest up to 64 deep, and the film makes no plate for them:

```vela
stage.groupWhole(mut s, layer.turned(layer.about(480.0, 270.0), -6.0 * (1.0 - u)), layer.faded(layer.plain(), u))
stage.groupClip(mut s, stage.rect(180.0, 90.0, 600.0, 360.0), 24.0)
stage.card(mut s, stage.rect(220.0, 130.0, 300.0, 180.0), 18.0, white, 0.3)
stage.groupBegin(mut s, layer.scaled(layer.about(560.0, 280.0), 0.8 + 0.2 * u))
stage.layerBegin(mut s, layer.moved(layer.rest(), 0.0, 40.0 * (1.0 - u)), layer.plain())
stage.card(mut s, stage.rect(430.0, 210.0, 260.0, 150.0), 18.0, blue, 0.3)
stage.layerEnd(mut s)
stage.groupEnd(mut s)
stage.groupEnd(mut s)
```

- `groupBegin` moves, scales and turns. Each layer goes to the frame once, through the product of all maps, so it stays as sharp as a layer outside a group.
- `groupWhole` also fades, blurs and blends its layers as one object. Without it, two cards that overlap show through each other during a fade. A blend mode of a layer inside meets only what is in the group.
- `groupClip` cuts the group at a rounded rect that moves with it. A group has one cut, and groups in each other cut together. The corners are circular, like those of `stagelayout.rounded`. A `card` has fuller ones, so it shows at the corners behind something cut to its size.
- Things in no layer are fine in a group. They get layers of their own, which count towards the 64 of a frame.
- A `matteSave` and its `matteUse` belong in the same `groupWhole`. `stage.adjust` belongs outside of one.
- A clip from `clipTo` that is set before a group turns with what it cuts, as in a layer. `groupClip` on a group around it stays.
- `--lint` and `--dump-layout` know the poses and the opacity of groups, and not their cuts.

### Around the stage

```vela
stagesketch.path(mut s, points, closed, fillet, pen, ink)   cubic, hexagon, roundRect, ripple, arrowHead
stageparticle.show(mut s, system, ns, additive, streak)
stagepuppet.bind(points, faces, pins, poses, mut out) -> Result<bool>   bend(mut s, puppet, targets, poses) -> Result<bool>
stageperformer.aim(eye, target, focal, x, y)   fit(height, points, x, y)   joint(p, take, which, ns) -> space.Spot
stagerise.word(mut s, trunk, key, words, x, y, st, ground, start, ns)   keyOf(key, letter)
stagerich.prose(mut s, trunk, words, x, y, st) -> x   badge(mut s, trunk, words, x, y, st, ink, fill) -> x

stagecamera.make(mut script, wide, high) -> Rig   pan, pushIn, reset, dim, knock   keep(mut b, rig, script) -> slot
stagecamera.roll(mut s, trunk, slot, fps) -> Pose   rollIn(..., shot)   plane(rig, pose, depth) -> layer.Pose
stagecamera.sample(rig, timeline, ns, shot, fps) -> Pose   film(mut s, pose)   filmed(mut s, rig, timeline, fps, shot) -> Pose

stagelens.closeUp(u, v, pitch, yaw, roll, zoom, bokeh, aspect)   focusPull(from, to, zoom, roll, progress, aspect)
stagelens.blend(a, b, u, aspect)   carryZoom   depthOfField   cover   flat()   set   get   project   unproject   blurAt
stagelens.show(mut c, s, trunk, pose)   film(mut c, pose)   showBy(jobs, mut c, s, trunk, pose)   filmBy(jobs, mut c, pose)
```

For parallax, draw a layer with `stagecamera.plane(cam, pose, 0.35)` behind the stage, or with a depth above 1 before it. `stagecamera.rigOf(trunk, slot)` returns `cam`.

### stagelayout: boxes that lay themselves out

Upstream draws every film through `ui.View` of Blood's own packages (`pkg/ui`), which shares out room among rows, columns, stacks and grids. `stagelayout` is that layout. It is a tree that is built anew for every frame and then placed on the stage as ordinary boxes, lines and pictures, so checks, layers and cameras treat it like anything else.

```vela
v = vector()
stagelayout.column(mut v, 10.0)
stagelayout.size(mut v, stagelayout.fixed(320.0), stagelayout.hug())
stagelayout.pad(mut v, 24.0, 20.0)
stagelayout.panel(mut v, 18.0, white)
stagelayout.write(mut v, "Harbor at dawn", title)
stagelayout.write(mut v, "A longer line wraps at the width of the card and pushes what is below it.", body)
stagelayout.row(mut v, 8.0)
stagelayout.write(mut v, "Lisbon", small)
stagelayout.space(mut v)
stagelayout.write(mut v, "06:42", small)
stagelayout.end(mut v)
stagelayout.end(mut v)
stagelayout.show(mut v, mut s, stage.rect(80.0, 60.0, 800.0, 420.0))
```

```vela
row(mut v, gap)   column(mut v, gap)   stack(mut v)   grid(mut v, gap)   track(mut v, length)
scroll(mut v, gap, offset)   list(mut v, rows)   rows(heights, heads, offset, view, over) -> Rows   end(mut v)
write(mut v, words, st)   button(mut v, words, st)   space(mut v)   room(mut v, w, h)
image(mut v, slot, w, h)   drawing(mut v, slot, w, h)   movie(mut v, slot, ns, w, h)

fixed(pt)   fill()   hug()   share(n) -> Length
size(mut v, w, h)   atLeast(mut v, w, h)   atMost(mut v, w, h)   pad(mut v, x, y)   insets(mut v, left, top, right, bottom)
align(mut v, Align)   justify(mut v, Justify)   rightToLeft(mut v)   leftToRight(mut v)
panel, rounded(mut v, radius, ink)   pill(mut v, ink)   border(mut v, width, ink)   shadow(mut v, blur, dy, alpha)
clip(mut v)   fade(mut v, opacity)   pose(mut v, scale, degrees, x, y)   name(mut v, key)
trim(mut v)   leading(mut v, pitch, whole)   rise(mut v, u, lift)

show(mut v, mut s, r)   place(mut v, r)   draw(v, mut s)
showBy(mut v, mut s, r, rig)   placeBy(mut v, r, rig)   drawBy(v, mut s, rig)
where(v, key) -> Rect   last(v)   find(v, key)   rectOf(v, at)   measure(words, st, limit) -> Extent
```

- The boxes `row` to `list` stay open until their `end`. The calls in the second block change the thing declared last, and after `end` that is the box just closed.
- A row and a column are as wide as their parent and as high as their content. A stack, a scroll and a list fill their parent. A row centers its children across. `Align.Baseline` puts lines of different sizes on one baseline.
- A `fill` shares what `fixed` and `hug` leave, within `atLeast` and `atMost`. Where room is short, short texts of a row keep their width and the long ones share the rest and wrap.
- To draw something of your own in a layout, leave a `room` with a `name`, and paint into `where(v, key)` after `show`.
- `showBy` measures with the letters in the trunk. Use it for a film's own fonts, whose widths `show` can only guess.
- `rows` picks the rows of a long list that a frame has to declare, and the header that stays at the top.
- `pose` shows a box and all it holds larger or turned, while the layout stays. That makes it a group of the stage.
- A box that cuts its children needs `rounded`, because a cut has circular corners.

[tests/stageflight.vel](../../tests/stageflight.vel) is a film of three seconds with a layout, groups in each other and joined letters. `--lint` finds nothing in it.

Left out, because a film has no use for them: text fields, focus, hover and press, springs between two layouts, terminal cells, accessibility, and the caches that keep a layout from one frame to the next.

### The kit

```vela
kitmac.desktop(mut s, app, menus, clock, alpha)   menuBar   window(mut s, r, title, tabs, look) -> clip   inside(r, tabs, look)
kitmac.light()   dark()   at(look, activeTab, alpha)   unfocused(look)   tabBar   lights
kitcursor.show(mut s, x, y, cursor, ring)   arrow()   of(shape)   clicking(cursor, down, ripple)   fading(cursor, a)
kitmenu.menu(mut s, items, x, y, open(hover, pop)) -> Rect   rowRect   dialog(mut s, words, sheet(pop), accent) -> Rect   buttonRect   fading(sheet, a)
kitterm.pane(mut s, r, path, size, alpha) -> Pane   command(mut s, pane, words, u)   output(mut s, pane, lines, ink)   caret   fading(pane, a)
kitaudio.addSpectrum(mut b, track, spec)   addWaveform(mut b, track)   spectrum   ring   waveform
kitchart.bars(mut s, r, title, names, notes, values, rising(start))   fading(bars, a)   sparkline   baseline   price   change
kitnote.redact   stamp   slam   comment(mut s, r, note, card, who)   cell   between
kittoken.begin, word, becomes, badge, leaves, bracket, sweep, when   add(mut b, w) -> slot   show(mut s, rig, slot, x, y, fps)
kitcode.begin, keep, insert, remove, put, step   add(mut b, w) -> slot   show(mut s, rig, slot, x, y, wide, sized(size), fps)
kit.clip(mut s, item) -> was   clipRect   typed(s, u)   wrap   rims   plate   red, yellow, green, blue(alpha) ...
```

Lists are text with one entry a line. `u` runs from 0 to 1.

### The kit under --lint

`--lint` applies upstream's rules, and some of upstream's own kit does not pass them. Type below 24 points needs a contrast of 4.5. The values below are upstream's, so they stay, and a film chooses around them.

| Report | Where it comes from | What a film can do |
| --- | --- | --- |
| `contrast_low` in a menu | White on the blue of the row under the pointer has 3.65 and its shortcut 3.28. A red row has 3.72 on light and 3.91 on dark. Shortcuts of a light menu have 3.92 | Use the dark menu on a dark ground, since its plate lets 2 % through. Leave out the row under the pointer and red rows, or accept the report |
| `contrast_low` in a dialog | White on the accent the film passes: 3.65 on `kit.blue`. On the red of `deleting` 3.91 | Pass a darker accent. `stage.ink(0, 98, 214, 1.0)` has 5.65 |
| `contrast_low` in a chart | Values above the bars of a light chart have at most 3.97 | Use `kitchart.night`, with 5.10. A value that crosses a line of the grid has 3.78 for a frame or two: another scale or start moves it past |
| `contrast_low` in a comment | The role stands in the author's color on a tint of the same color: teal (13, 148, 136) has 3.30, `kit.blue` 3.22 | Give a light card a dark color: (29, 78, 216) has 5.80. The dark card passes with either |
| `text_size_step` | A menu, a dialog and the reaction of a comment open by growing, letters included | Open them at `pop` 1. Fade the dialog with `kitmenu.fading`, the comment with its `alpha`, and scale the menu in a layer |
| `pop-in` | Bars, the redaction bar, the first typed letter and the output of a terminal are drawn at full ink at once | Let them start while what holds them fades in: `kitchart.fading`, the `alpha` of the pane, or an ink with `stage.fade` |
| `pop-out`, `jump` | A caret that is left out after the typing, or that moves on to the next row | Fade it with `kitterm.fading` before the output comes |

A slow fade of dark type on a light ground is reported in its last frames, because even black on white has only 5.25 at an alpha of 0.85, from which on the rule counts. Three frames do: `clock.ramp(ns, start, clock.ms(50))`. The bars of a light chart start too late for that, so a light chart is always reported.

Type that moves must not stand on whole pixels. `stagecamera.roll`, `kitcode` and `kittoken` let go of them by themselves, but `stage.rise` and `stage.roll` do not, as upstream without `auto_glide`. Under a camera, call `stage.loosen(mut s, 1.0)` before them. A part of your own that knows its moves passes them to `kit.looseOf` and that to `kit.letGo(mut s, own)`, which heeds the camera too.

### comp

```vela
w = vector()
comp.begin(mut w)
card = comp.make(mut w, 960.0, 540.0, motiontime.film(), clock.sec(3.0))
comp.content(mut w, 0, clock.sec(3.0))
root = comp.make(mut w, 960.0, 540.0, motiontime.video(), clock.sec(8.0))
comp.nested(mut w, card, clock.sec(1.0), clock.sec(4.0))
comp.startsAt(mut w, i64(clock.sec(1.0)))
comp.place(mut w, 40.0, 0.0)
slot = comp.add(mut b, w, root)
```

Rates belong to compositions, and all lengths and times are nanoseconds. After `content`, `null` or `nested`, these change the new layer: `hide`, `follow(parent)`, `startsAt`, `stretched`, `posed`, `anchor`, `place`, `scale`, `turn`, `fade` and `basis`. After `animate` and `bind(comp, layer)` come `placeKeys`, `scaleKeys`, `turnKeys` and `fadeKeys`. In a frame:

```vela
walk = vector()
comp.start(mut walk, rig, slot, ns)
while comp.more(mut walk, rig) {
    leaf = comp.leaf(walk)      // id, comp, layer, depth, source ns, frame, time
    look = comp.world(walk)     // map, opacity
    stage.layerMapped(mut s, look.map, layer.faded(layer.plain(), look.opacity))
    ...
    stage.layerEnd(mut s)
}
```

`compile`, `seek`, `step`, `frameNs`, `frameAt` and `sourceNs` return a `Result`, and `step` takes a callback that remaps time.

### track2d

```vela
frames(w, h) -> u8[]   gray(canvas) -> u8[]   anchor(image, w, h, region, model, mut store) -> u64[]   advance(mut t, mut store, image) -> Problem
sample(t) -> Sample   motion(t) -> Transform   project(transform, x, y)
pyramid   point   points   detector   detect   estimate   mask, polygon, key, corner   support   draw   ...Masked
```

## Differences

- **Order.** Shapes, text and pictures land in the order they were declared. Upstream draws all quads and then all text in each layer.
- **Text** stands at its exact place unless `stage.loosen` pulls it to whole pixels, as the camera does at rest. Fonts that change the shape of signs by their neighbours without joining them, such as the arrow "->" of programming fonts, keep the single signs. Beside a colon, a figure followed by a capital of another script counts as Latin. Widths are within 0.0007 em per letter of the system's. ROUNDED is up to 0.80 pixels off, and SERIF up to 0.46.
- **Edges.** Straight sides cover pixels by area, and SVG and animated text are filled exactly. There is no tolerance and no budget of triangles for them. Shadows are within 0.0006 of the exact Gaussian.
- **Clips** cut by every clip around them, including the round corners of the outer ones.
- **Layers.** Upstream flattens a layer to a texture as large as the frame, so what stands outside is lost. Here it slides in whole. A layer with effects or a puppet is still cut at the frame. Layers do not nest, as upstream, but groups of them do.
- **Groups.** Upstream has them in project files only, draws an isolated group on a canvas as large as the frame and maps that once more. Here its layers go through the whole chain at once, which is sharper, and stand where upstream puts them. Upstream refuses an isolated group in another one and has no cut for a group.
- **Sketches** share the 4,096 strokes of a frame. The 384 of one upstream sketch are dropped.
- **stage.adjust** takes no color to clear with.
- **Puppets.** Folds are judged by relative area, with 1e-7 as the limit.
- **Lens.** `stagelens` matches the Mac shader to 3e-15. From a blur of 6 pixels on it samples every second pixel, up to 0.0083 off. `gradelens` ports the Linux lens, takes the same poses and suits drafts.
- **Rising word.** The cuts between its letters come from the font in the trunk instead of upstream's estimate, which is up to 12 points off in twelve letters of 64 points. Its letters fade for 120 ms as upstream, so at 30 frames a second the last step falls from up to 0.28, and at 24 a letter can appear at full ink in one frame. The checks of `verifyrules` then report it. At 60 they find nothing.
- **Letting go of pixels.** There is no `auto_glide`. What it does before a move under an open shutter is in `stagecamera.roll`, `kitcode` and `kittoken`: text lets go in the frame before the move at the latest. `Pose.loose` keeps upstream's fifths.
- **Kit.** Themes are light or dark instead of a struct of colors. The dark look of charts is new. `kit.role` and `kit.tone` are the inks and surfaces of upstream's theme (`pkg/ui/tokens/theme.blood`), which `kitcode` uses. They have a contrast of 4.5 or more on the grounds of the kit, also while a line turns red or green, but not yet while it fades in.
- **kittoken** computes every pose from the time instead of a compiled timeline, and does not round to 1/256.
- **comp** uses `f64` but refuses the numbers that overflow upstream's `f32`. Errors are messages. A child of a parent without area stays flat also at rest. Upstream does that only for animated parents.
- **track2d** uses `f64`, up to 3.4e-7 pixels from upstream's `f32` results. `gray` replaces ffmpeg's conversion.
- **Baselines in stagelayout.** Upstream lays a row out as if a baseline were 0.923 of the size below the top of a line, and draws it at 0.993. Beside a title of 44 points a label of 14 then stands 2 points off. Here the layout uses the place where the letters are drawn. Lists add up the heights of their rows for every frame, where upstream keeps a Fenwick tree.

## Time

Milliseconds for one 1920 by 1080 frame on one thread of an M4 Pro that was also busy with other work. `film` renders frames in parallel.

| Scene | ms |
| --- | --- |
| The card above, with its camera move | 18 |
| Desktop with a window, menu, terminal, dialog and pointer | 41 |
| Card between two blurred parallax layers, 4 and 14 points | 218 |
| Two turned cards with shadows, as layers, in a `groupBegin`, in a faded `groupWhole` with a cut | 41, 41, 48 |
| Lens without blur, on 1, 4 and 10 processes | 160, 64, 47 |
| Lens with a blur of 9 pixels over most of the frame, the same | 1,370, 400, 230 |
| Lens with a blur of 40 pixels, the same | 1,230, 370, 190 |
| Tracker: gray, pyramid, corners, 200 points both ways, homography | 9, 0.9, 18, 1.4, 0.1 |

The number of processes never changes a bit of the lens. Pass `shot.jobs`.

A blurred layer costs as much as the box around all it holds. Two dots in opposite corners are cheaper in a layer each.

The tracker finds a translation within 0.012 pixels, where upstream allows 0.05, and a homography within 0.064, where it allows 0.15.

The tests write pictures of every kit component, of nine moments of a camera move and of compositions to `.build/test/NAME/`.

## Requests

- docs/COVERAGE.md: the rows for `ui.View`, for groups of layers and for letters that join are done.

## Language gaps

A condition cannot go on in the next line:

```vela
if a > 1
    && a < 5 { ... }                     // [syntax_error] Expected '{', found '&&'
```

`match` takes enums and no numbers:

```vela
match i { 0 { ... } _ { ... } }          // [syntax_error] Expected a name, found '0'
```

The parameters of a closure cannot be given types, which a reader would like to see:

```vela
each(fn[k](x: u64) { return x * k })     // [syntax_error] Expected ')', found ':'
```
