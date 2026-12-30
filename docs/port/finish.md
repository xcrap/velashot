# finish

Project titles, captions and SVG artwork, tracks and the cameras that follow them, stabilising, matching, and the four cleanup commands. Every command answers with a plan of edits. A source file is never written.

## Coverage

| Upstream file | State | Notes |
| --- | --- | --- |
| text/font_list.blood | done | `projecttextfont`. `native/mac/fontlist.m` asks Core Text for the list and for the file of a name, from the font half of upstream's src/mac/project_os_mac.m |
| text/typography, typography_layout, typography_probes .blood | done | `projecttext` |
| text/fit_text, fit_text_fit, fit_text_measure .blood | done | `projecttextfit` |
| text/captions, captions_layout, captions_ops, captions_ops_cli, captions_ops_plan .blood | done | `projecttextcue`, `projecttextcaption` |
| text/svg, svg_plan, svg_xml .blood | done | `projecttextsvg`, the strict profile in front of `svg.parse` |
| text, the three test files | partial | The fitting and SVG tests are ported. The four tests in font_list_tests run only on Linux upstream; their fonts, fitting and caption cases are tested with fonts of this project, and the check for fallback fonts is not ported |
| tracking/pin, pin_track .blood | done | `projecttrackpin`, the saved track format and the pin of a clip |
| tracking/surface, surface_bind, surface_cloth .blood | done | `projecttracksurface`, `projecttrackcloth` |
| tracking/follow, follow_math .blood | done | `projecttrackcamera`, `projecttrackfollow` |
| tracking/landmarks.blood, landmarks_picture.blood | done | `projecttracklandmarks` merges `projectmediapcm` audio and `projecttrackpicture` RGB scene scores |
| tracking/stabilize, stabilize_math, stabilize_verify .blood | done | `projecttrackstabilize`, `projecttracksteady` |
| tracking/match, match_cli .blood | done | `projecttrackmatch` |
| tracking/surface_tests.blood | done | |
| tracking/landmarks_tests.blood | done | `tests/projectmediapcm.vel` and `tests/projecttracklandmarks.vel` |
| cleanup/clone, clone_cli, clone_plan .blood | done | `cleanupclone` |
| cleanup/clone_search, clone_search_score .blood | done | `cleanupsearch` |
| cleanup/occlude, occlude_cli .blood | done | `cleanupocclude` |
| cleanup/occlude_fit.blood | done | `cleanupmatte` |
| cleanup/occlude_letters.blood | done | `cleanupletters` |
| cleanup/color_holdout.blood | done | `cleanupholdout` |
| cleanup/color_holdout_lut.blood | done | `cleanupcube` |
| cleanup/qualify.blood, qualify_plan.blood | done | `cleanuphue`, `cleanupqualify` |
| cli/picture_host.blood | done | `picturesolids` and `tools/solids.vel`: the two path traced scenes of the picture check |
| tools/picture_check.blood, the two path traced scenes | done | in `commandspictures`, which draws them with `tools/run.sh solids`. The rest is in commands.md |

The measuring half of project/host/project_generator, project_glyph and project_path .blood is here too, in `projecttextglyph`.

Some topics of this work package have no file of their own upstream. Finding and matching features and the robust fits are in `track2d`. Clean plates, patches and seams are the `clone` command. In these three folders upstream has no lens distortion, no fill from other frames and no matching of grain, so there was nothing to port.

## Functions

### An example

It covers a mark on a tracked wall with the wall beside it, and draws a frame of the result.

```vela
import cleanupclone
import projectdoc
import projectdoccheck
import projectmedia
import projectops
import projectrenderpreview
import projectrenderscene

fn work(mut raw: u8[]) -> Result<bool> {
    d = vector()
    projectdoc.begin(mut d)
    args = stringVector()
    projectdoccheck.eachName("/films/cut.json --plate a --track /films/wall.json --box 264 154 72 52 --suggest", mut args)
    said = cleanupclone.verb(mut d, args, projectmedia.look)?
    reply = projectdoc.parse(mut d, said)?
    p = projectrenderscene.load(mut d, "/films/cut.json")?
    doc = projectops.apply(mut d, p.doc, projectdoc.get(d, reply, "ops"), false)?
    q = projectrenderscene.checked(mut d, doc, "/films")?
    return projectrenderpreview.scaled(mut d, q, 12, 640, 360, projectrenderpreview.whole(d, q), false, mut raw)
}
```

`d` is the document tree of [edit.md](edit.md). `look` is the callback of `projectdocvalid`; with real files it is `projectmedia.look`.

### Commands

`verb(mut d, args, look) -> Result` answers with the JSON text of the reply. `args` leaves out the name of the command.

| Command | Function | What it does |
| --- | --- | --- |
| `fonts` | `projecttextfont.fonts(mut d, args)` | searches the installed fonts |
| `fit-text` | `projecttextfit.fitText(mut d, args, look)` | the largest size and the best line breaks for a box or a path |
| `captions` | `projecttextcaption.captions(mut d, args, look)` | titles for an SRT file or a transcript |
| `svg` | `projecttextsvg.verb` | an SVG file as path clips and groups |
| `follow` | `projecttrackcamera.verb` | a camera that keeps a tracked point in place |
| `landmarks` | `projecttracklandmarks.verb(mut d, args)` | picture cuts, audio onsets, silences and beats |
| `stabilize` | `projecttrackstabilize.verb` | keys that take the shake out of a shot |
| `match` | `projecttrackmatch.verb` | a grade that brings a shot to another one |
| `clone` | `cleanupclone.verb` | covers a blemish on a tracked plane |
| `occlude` | `cleanupocclude.verb` | a subject passes in front of a title, by brightness |
| `holdout` | `cleanupholdout.verb` | the same by color, with a new .cube file |
| `qualify` | `cleanupqualify.verb` | selects a color and can turn its hue |

Run `./velashot project landmarks shot.mov --rate 30 --from 60 --to 180 --picture-threshold 0.3 --json` to find cuts on the picture clock. The range includes frame 60 and excludes 180. FFmpeg scores RGB changes, including changes between colors of similar brightness. Lower the threshold toward 0.01 to include smaller changes or raise it toward 0.99 for stronger cuts. The default is 0.3.

The minimum gap applies separately to picture and audio. A picture cut and an onset at the same frame both appear. `--limit` keeps the strongest combined cuts and `truncated.cuts` gives the number omitted. A video without sound has null audio metrics and an empty silence list.

`svg`, `follow` and `clone` also have `plan(…) -> Result<u64>` with the edits as a node. The dispatcher in `projectcliplan` uses those and adds `preflight`.

### Titles

```text
projecttext.metrics(mut d, doc, base) -> Result<u64>            what every title of a project measures
projecttext.validateLayout(mut d, doc, summary, base) -> Result refuses titles that do not fit
projecttext.letterInk(mut d, generator, rect, base) -> Result<u64>
projecttextfit.fit(mut d, options, look) -> Result<u64>
projecttextcaption.plan(mut d, doc, options) -> Result<u64>
projecttextcue.read(mut d, path, rate, limit, clip, mut keys, mut texts, mut times, mut spans, mut first) -> Result<Found>
projecttextfont.resolve(mut d, words, base, field) -> Result<u64>   the exact face of a title, or a refusal
projecttextfont.catalog(mut rows)                                   four texts a face: PostScript name, family, style, path
projecttextfont.installed(name) -> Result                           the file of an installed face
projecttextsvg.check(source) -> Result                              call it before svg.parse
projecttextglyph.line(face, s, size)   envelope(l, low, high, align)   rail(…)   railAt(r, frame)   arc(…)
projecttextargs.parse(args, plan, mut names, mut values, mut rest)  the arguments of any project command
```

### Tracks

```text
projecttrackpin.read(mut d, path) -> Result<u64>                a checked track file
projecttrackpin.pack(mut d, pin, base, field) -> Result<u64>    the answer to projectdocvalid.Ask.Pin
projecttrackpin.sample(mut d, pin, track, frame) -> Result<u64>
projecttrackpin.surface(mut d, v, field)     projecttracksurface.mesh(mut d, v, field)
projecttrackfollow.points(mut d, v, field)   the answers to projectdocpose.Need
projecttracksurface.validate(d, track)   bound(mut d, v, field)   bind(mut d, pin, mut table, mut known)
projecttracksteady.correction(path, sure, sigma) -> f64[]       jitter(path, radius)   keyframes(path, mut keep)
projecttrackround.near(x, digits) -> f64                        rounds like Python's round()
```

### Sound for analysis

```text
projectmediapcm.ran(program, args, seconds, log) -> Result   runs a decoder with a time limit; `log` keeps its error output
projectmediapcm.detail(said) -> string                       the end of an error output, at most 1000 bytes
```

### Installed fonts

Core Text does not survive a fork, and a project looks its fonts up before its workers start. So the program starts itself again for a moment, that copy asks Core Text, and the answer comes back over a pipe. A font that was found is kept for the life of the program.

| Call | Time |
| --- | --- |
| The whole list, 696 faces | 0.1 s |
| The file of a name, the first time | 20 ms |
| A name that is not installed | 20 ms, 100 ms from the folders |

`tests/projecttextfont.py` asks Core Text itself and sorts by upstream's rules. All 696 rows are the same and in the same order, and so are the answers of the command `fonts` to six searches. In a separate check, the reason why a face can or cannot be used agreed for each of the 696.

### Cleanup

```text
cleanupclone.region(mut d, ask, mut quad)   grow(mut d, area, margin, mut quad)
cleanupsearch.suggest(mut d, p, plate, track, start, pictures, quad, area, center, how) -> Result<u64>
cleanupocclude.plan(mut d, p, base, plate, target, seed, protect) -> Result<u64>
cleanupholdout.plan(mut d, p, plate, target, samples, path, mut made) -> Result<u64>
cleanupqualify.plan(mut d, p, clip, time, sample, exclude, target) -> Result<u64>
cleanupcube.cube(subject, behind, mut table) -> string          alpha(table, color) -> f64
cleanuphue.measure(mut d, pixels, mut colors, mut node) -> Stats
cleanupframe.shots(mut d, p, frames, width, height, crop, clear, mut raw) -> Result<bool>
```

### Measured on footage with a known answer

The tests make their own films, so the right answer is known.

| Check | Result |
| --- | --- |
| A plane that moves by a known homography, 24 frames, worst corner | 0.195 px off at 640 x 360, 0.174 px at 1920 x 1080 |
| `clone` over a red mark on that plane, at 640 x 360, mean difference from the clean film in codes of 255 | 107, 104 and 105 before; 0, 0.29 and 0.34 after, at most 2 |
| The same at 1920 x 1080, frame 22 | 108.5 before, 0.91 after, at most 7 |
| `stabilize`: shake of the camera | 1.318 px filmed, 0.031 px in the rendered result |
| `match`: a shot at 0.8 times the light, error of the pairs | 14.1 before, 0.5 after |
| `occlude`: how much of the title shows in front of the figure | at most 1.3 % at 640 x 360 and 2.3 % at 1280 x 720; all of it shows in front of the wall |
| `holdout`: the title over a ball as bright as the sky behind it | none of it over the ball, all of it beside |
| `qualify`: orange to green | every orange pixel turns, no other pixel changes, hue 0.05 degrees off |

Two runs of `stabilize`, `match`, `clone`, `occlude`, `holdout` and `qualify` give the same bytes, and so do two trackers that run at once. None of these packages starts workers, so their number cannot change a result.

### The two path traced pictures

```text
picturesolids.light(name, seed, samples, soft, jobs) -> u64[]     finish(name, jobs, mut c)
picturesolids.save(path, name, jobs) -> Result<bool>              run(args, mut out, mut err) -> u64
```

`velashot pictures solids solids-lens` checks them against `tests/pictures`. Each has 320 x 180 pixels, 128 samples and 6 bounces, and takes about 3 seconds.

Bloodshot's pictures of the same scenes are in `tests/solids`. Its random numbers are others, so a pixel says little: it holds the noise of both pictures. The test compares the means of areas of 8 x 9 pixels, which have about a ninth of that noise and still show a wrong light, color or edge. The unit is a code of 0 to 255.

| Scene | Mean of all | Spread of the areas | Worst area |
| --- | --- | --- | --- |
| `solids-lens`, reflections softened as in their picture | -0.06 | 0.74 | 8.1 |
| `solids`, as approved | -0.40 | 1.05 | 13.1 |
| `solids-lens`, as approved | -0.45 | 1.10 | 12.0 |

The test takes 13 seconds and has limits for the first two rows. I broke the scenes in nine ways to see what they catch. They catch a tenth less light from one lamp, brass of roughness 0.2 instead of 0.16, glass of index 1.45 instead of 1.5, and five coarser mistakes. They miss a lens opening of 0.07 instead of 0.09. The approved pictures in `tests/pictures` catch that one.

What is left between the pictures:

- **Bright dots.** Ours have more of them on the walls, the block and the floor. They are light that goes from a matte surface to the brass ball and on to a lamp. Bloodshot's pictures look as if drawn with `filterGlossy` 3, which softens such reflections. Its source at c3226e3 has 0 and the scene does not change it, so ours has 0. With 3 the two agree, as the first row shows. The history of its source is not here, so I cannot prove when its pictures were drawn.
- **A dark band** on the backdrop of their `solids`, in the rows 91 to 99 and up to 30 % of a lamp. It is an error of theirs. Their rays start very close to the surface where a coordinate is just above 1/32, and in 32-bit numbers some hit the triangle that they leave. A count with their formula gives the same rows and about the same loss. Ours has no band.
- **Coarser noise under the lamp** in their `solids-lens`. The mean light is the same and so is the light of one hit, but the hits are less even: 1.27 times the variance of chance. Their sampler at c3226e3 gives 0.84 in a count with its table and hash, so their picture was not drawn with that one either. This is noise, not light. I did not find what drew it.

### Time

1920 x 1080 frames, the best of three runs on a Mac that was busy with other builds. The first two columns are for drawing a frame of the project without and with the edits.

| Edit | Before | With the edits | Making the plan |
| --- | --- | --- | --- |
| `clone` | 61 ms | 200 ms | 0.3 s with an offset, 0.8 s with `--suggest` |
| `occlude` | 49 ms | 219 ms | 2.7 s |
| `holdout` | 63 ms | 271 ms | 0.4 s |
| `qualify` | 50 ms | 136 ms | 0.5 s |

Tracking a homography on a region of 1200 x 720 takes 10 ms a frame. A title alone draws in 20 ms a frame.

## Differences

- **Installed fonts.** When Core Text gives no answer, the list comes from the font folders. Upstream refuses with "system font catalog unavailable". The folders do not have the named styles of a variable font and the fonts that Adobe syncs.
- A missing glyph is reported without its place in the font list. The letters of `occlude` give the title's own message for it.
- A path of `arc` has no `triangles`, and there is no limit on them. Titles are drawn on the CPU.
- Widths of text come from the shaping in `typeset`, not from Core Text.
- **Smaller pictures.** When a side of the picture is longer than 960 pixels, `occlude` measures it at 960. The frame is drawn whole and shrunk with an area mean. Upstream uses vImage, which sharpens edges a little, so the last digits of its diagnostics differ.
- `match`, `stabilize` and the cleanup commands draw and track on the CPU. Upstream uses Metal.
- `sin`, `cos`, `atan2`, `exp` and `hypot` come from `num` and `projectdocgen`, so the last bit can differ from upstream's.
- `verb` of `svg`, `follow` and `clone` leaves out `preflight`. The command adds it. The other commands have it already.
- The arguments of a command are read more simply. A flag cannot be shortened.
- The position in an error about broken UTF-8 counts the byte order mark.
- Track frame numbers have to fit `i64`.
- `ffprobe` has no time limit. The decoder of `landmarks` and `audio-keys` stops after 60 seconds, as upstream's does.
- A zero byte in what `ffmpeg` says becomes U+FFFD, because a Vela string cannot hold it.

Two things to know, which are the same upstream:

- On smooth footage the tracker can find very few points and still report full confidence. On a wall with large soft spots it used five points and was up to 18 px off.
- The soft edge of a `clone` mask reaches about 6 px inwards, so the box has to be that much larger than the mark.

## Requests

None.

## Language gaps

A row of `vectors` can be passed to a function, but not used in place. Lists of lists became one flat list with start positions.

```vela
t = vectors(2)
push(mut t[0], 5)     // [buffer_argument] push needs a named vector
n = t[0].len          // [syntax_error] Vela reads .len from a named value. Assign the part before it to a local first
print(text(t[0][1]))  // [syntax_error] Expected ')', found '['
```

A literal list cannot be indexed, so small tables need a name or a chain of `if`.

```vela
x = [1, 2, 3][1]      // [syntax_error] Expected a newline or '}' after the statement, found '['
```
