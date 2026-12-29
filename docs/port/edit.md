# edit

The timeline, the project file and the operations on it. A project written by Bloodshot loads here with the same meaning, and the other way round.

## Coverage

| Upstream file | State | Notes |
| --- | --- | --- |
| edit/sequence, ops, retime, inverse .blood | done | `edit` |
| edit/ramp.blood | done | `editramp` |
| project/doc/json, json_write, clock .blood | done | `projectdoc`, `projectdocnum`, `projectdoccheck` |
| project/doc/document, groups, comps_nest .blood | done | `projectdocvalid`. Reading media goes through a callback, see Ask |
| project/doc/save.blood | done | `projectdocsave` |
| project/doc/folders, package_write, package_write_seal .blood | done | `projectdocpack` |
| project/doc/verify_package, verify_package_links .blood | done | `projectdocverify` |
| project/doc/os_bridge.blood | partial | What saving and packing need of files and folders, in `mediafolder` and `host`. Fonts, the colour profile, JPEG, child processes and sockets belong to the packages that use them |
| project/doc/manifest, manifest_exr, manifest_scene .blood | done | `projectdocscene`. The placement of pictures is in `projectdocpose`. Surfaces, live plates and movie timestamps come from the caller |
| project/doc, the five test files | partial | Tests of the parts above. The tests of commands that belong to other packages are not here |
| project/schema/effects, transform, transition, transition_curves, curve_diff .blood | done | `projectdocfx`, `projectopscut`, `projectopsdiff` |
| project/schema/generators, particles .blood | done | `projectdocgen` |
| project/schema/ramp.blood | done | `projectdocramp` |
| project/schema/varispeed.blood | partial | Decoding the sound and the worker belong to media |
| project/schema/contract, schema_core, schema_effects, schema_planners .blood | done | `projectdocschema` |
| project/schema/pose, pose_curves .blood | done | `projectdocpose` |
| project/schema/sample, sample_events .blood | done | `projectdocsample`, `projectdocevents` |
| project/schema/camera.blood | done | `projectdoccamera`. The caller reads the track file |
| project/schema/place.blood | done | `projectopsplace` |
| project/schema/overlay.blood | done | `projectdocoverlay`. The caller runs the film |
| project/ops/ops_apply_cli.blood | partial | `projectopsfile`. `--preflight` waits for the renderer |
| project/ops, the other twelve files | done | `projectops`, `projectopscore`, `projectopsprops`, `projectopscut`, `projectopsdiff`, `projectopsundo` |
| project/cli/help.blood | done | `projectdochelp`, with the verb table of cli/dispatch.blood |
| project/render/pack*.blood, five files | done | `projectpack`, `projectpackkeys`, `projectpackparticles`, `projectpackfx`, `projectpacklayers` |

## Functions

### An example

It loads a project, checks it, changes one clip, saves the result and takes the change back.

```vela
import projectdoc
import projectdocsave
import projectdocvalid
import projectops
import projectopsundo

fn work() -> Result<bool> {
    d = vector()
    projectdoc.begin(mut d)
    doc = projectdocsave.read(mut d, "cut.json")?
    summary = projectdocvalid.check(mut d, doc, ".", projectdocvalid.unseen)?
    print("canvas " + text(projectdocvalid.width(d, summary)))
    clips = projectdoc.get(d, doc, "clips")
    for i in 0..projectdoc.count(d, clips) {
        clip = projectdoc.item(d, clips, i)
        media = projectdocvalid.mediaOf(d, summary, projectdoc.getText(d, clip, "src"))
        print(projectdoc.getText(d, clip, "id") + " starts at " + text(projectdoc.getInt(d, clip, "at", 0)))
        if projectdoc.getFlag(d, media, "is_generator", false) { print("  drawn, not read from a file") }
    }
    ops = projectops.parse(mut d, "[{\"op\":\"set\",\"id\":\"c1\",\"fields\":{\"opacity\":0.5}}]")?
    edited = projectopsundo.change(mut d, doc, ops)?
    after = projectdocvalid.check(mut d, edited.doc, ".", projectdocvalid.unseen)?
    inputs = stringVector()
    projectdocsave.save(mut d, edited.doc, projectdocsave.outputPath("next.json"), after, true, "", "", inputs)?
    back = projectops.apply(mut d, edited.doc, edited.undo, false)?
    if projectdoc.equal(d, back, doc) { print("undone") }
    return success(true)
}

fn main() {
    done = work()
    if !done.ok {
        p = projectdoc.problem(done.error)
        fail(p.code + " at " + p.field + ": " + p.message)
    }
}
```

`unseen` answers without opening any media. A program that renders passes the `look` of the media package instead.

### The layout in memory

One `vector` named `d` holds every value of every document of a session. A value is its place in it, a plain `u64`.

| Value | Meaning |
| --- | --- |
| 0 `projectdoc.NONE` | not there: what `get` answers for a missing field |
| 1 `NULL`, 2 `FALSE`, 3 `TRUE` | the JSON words |
| any other | a node |

The first word of a node has its kind in the low 8 bits and a count above them. Read nodes with the functions below, not by their words.

| Kind | After the first word |
| --- | --- |
| `Int` | the value, an `i64` |
| `Float` | the bits of the `f64` |
| `Big` | the digits of an integer too large for an `i64`, as text |
| `Text` | the bytes, eight to a word |
| `List` | one value for each item |
| `Map` | a key node and a value for each field, in the order of the file |

Nodes never change. An edit writes new nodes and shares the old ones, so:

- Copying a document is copying one number, and undo is going back to an older number.
- `d` only grows. In a long session, `projectdoc.graft(d, doc, mut other)` copies one document into a fresh vector.
- A function that only reads takes `d`. One that builds takes `mut d`.

### Reading, in `projectdoc`

| Function | Returns |
| --- | --- |
| `begin(mut d)` | starts the vector. Call it once |
| `kind(d, v)`, `isMap`, `isList`, `isText`, `isBool`, `isInt`, `isWhole`, `isNumber` | what a value is. `isWhole` includes `Big` |
| `isNothing(v)` | true for `NONE` and `NULL` |
| `count(d, v)` | items, fields or bytes |
| `item(d, list, i)` | an item of a list |
| `keyOf(d, map, i)`, `valueOf(d, map, i)` | a field by its place |
| `get(d, map, key)`, `has(d, map, key)` | a field by its name |
| `getText(d, map, key)`, `textOr(d, map, key, other)` | its text, "" without one |
| `getInt(d, map, key, other)`, `getFlag`, `getNumber` | its value, `other` when it is missing |
| `whole(d, v, other)`, `number(d, v, other)`, `textOf(d, v)` | the value itself |
| `is(d, v, "text")`, `typeIs(d, v, "path")` | compares a text, or the field `type`, without making a string |
| `rowWith(d, list, "id", id)` | the place of the first map with that field, or `count` |
| `equal(d, a, b)` | the same content |

### Building and changing, in `projectdoc`

| Function | Use |
| --- | --- |
| `int`, `real`, `words` (all with `mut d`), `flag(b)` | a value |
| `add`, `addText`, `addInt(mut d, mut pairs, key, value)`, then `made(mut d, pairs)` | a map from a `vector` of pairs |
| `listed(mut d, items)` | a list from a `vector` of values |
| `with(mut d, map, key, value)`, `without(mut d, map, key)`, `merged(mut d, base, over)` | a changed copy of a map |
| `placed(mut d, list, i, value)`, `put(mut d, list, i, value)`, `dropped(mut d, list, i)` | a changed copy of a list: item replaced, inserted, removed |
| `parse(mut d, text)` | a document from JSON |
| `encode(d, v)`, `pretty(d, v)`, `canonical(d, v)` | JSON on one line, with two spaces, and with sorted fields for hashing |
| `revision(d, doc)` | the SHA-256 that `--base` and the undo receipts name |

Fields that may hold a fraction are read with `projectdoccheck.speedOf(d, clip, path)`, `rateOf(d, doc)` and `ratio(d, v, field, low, high)`. They give a `linalg.Ratio`.

### Errors

A failure is a `Result` whose text has four parts. `projectdoc.problem(error)` gives `Problem{code, field, message, extra}`, and `errorReply(error)` the JSON the command line prints. `field` is the path in the document, such as `clips[0].track`.

| Make one with | Code |
| --- | --- |
| `invalid(field, message)` | `invalid` |
| `require(ok, field, message)?` | `invalid`, when `ok` is false |
| `broken(message)` | `failed` |
| `usage(message)` | `usage` |
| `delegate(message)` | `not_implemented` |
| `trouble(code, field, message, extra)` | your own |

### Checking, in `projectdocvalid`

`check(mut d, doc, base, look)` checks the whole project beside the folder `base`. It answers with the summary, a map in the same vector:

| Field | Content |
| --- | --- |
| `rate`, `width`, `height` | the canvas. The rate is a text such as `30000/1001` |
| `media` | a record for each source. `mediaOf(d, summary, id)` finds one |
| `children` | each child project once: `path, doc, media, rate, width, height, pins`. `childOf(d, summary, path)` |
| `pins` | the tracking pin of a clip, by clip ID. `pinOf(d, summary, clip)` |
| `needs_layout` | some text has to be laid out before drawing |

A media record has `id, video, audio, still, is_generator, is_comp, is_lut, width, height, rotation, frames, rate, seconds, path, sha256, font_sha256, needs_layout, sar_num, sar_den, json`. Make one with `record(mut d, id, json, path)`, which reads those fields from the map `json`. `frames` is `NULL` when unknown.

### Ask

The checker never opens media. It calls

```vela
look(mut d: vector, what: projectdocvalid.Ask, v: u64, id: string, base: string, field: string) -> Result<u64>
```

`field` is the path to name in an error. `base` is the folder that paths start from. When it is "", `v` already holds whole paths or needs none.

| `what` | `v` | Answer |
| --- | --- | --- |
| `File` | the path as authored, a text | a media record |
| `Take`, `Sequence` | the source object | a media record |
| `Plate` | `{source, width, height, rate}`: a live source, with the canvas and rate of the project | a media record |
| `Plate` with an empty `id` | `{media}`, once after all sources | anything. Fail when the plates do not fit together |
| `Face` | a text source with a font file | `{font, sha256}` |
| `Pin` | the `pin` of a clip | the pin, packed. For a pin with `clone` also `track_size`, `[width, height]` of the track. The check compares it with the canvas and takes it out |
| `Bind` | `{doc, media, pins}` | the pins, bound to the pictures they follow |
| `Pictures` | a media record | how many pictures the movie has, an integer |
| `Tail` | `{clip, media, rate}`, without `clip` for a new project | the project frames a last picture still covers, or `NONE` |

`projectdocvalid.unseen` treats every file as a movie of a day with sound. It refuses takes, plates and sequences with `not_implemented`.

### Files, in `projectdocsave`

| Function | Use |
| --- | --- |
| `read(mut d, path)` | a project from a file |
| `checkBase(d, doc, expected)` | the revision. Fails when `expected` is another one |
| `save(mut d, doc, out, summary, replace, guard, revision, inputs)` | writes whole or not at all. Never replaces a file the project uses |
| `relocate(mut d, doc, base, out)` | the document with its paths spelled for a file in another folder |
| `start(mut d, inputs, out, how, look)` | a new project from media files, `init` |
| `answer(mut d, reply)` | a reply map as the JSON line of the command line, `ok` first |

`projectdocpack.run` and `projectdocverify.run` are `package` and `verify-package`.

A save locks the output folder while its file appears, so writers take turns. The revision is checked under that lock. A package shares a lock on the folder of the project from its last check until it is in place.

### Operations

| Function | Use |
| --- | --- |
| `projectops.parse(mut d, text)` | operations from JSON, or the undo in a receipt |
| `projectops.apply(mut d, doc, operations, false)` | the edited document |
| `projectopsundo.change(mut d, doc, operations)` | `Edited{before, doc, report, undo}` |
| `projectopsdiff.diff(mut d, before, after)` | what changed, and the frames to render again |
| `projectopsfile.run(mut d, path, operations, how, look)` | the command `apply` on a file |

`apply` checks groups and layers but not the media. Run `projectdocvalid.check` on the result before saving it. `projectdocschema.contract(mut d)` is the contract of every field and operation, with examples.

### The scene, in `projectdocscene`

The scene manifest is what the renderer draws from: a map with every default filled in.

```vela
how = projectdocscene.Scene(start, end, "png", 17, false)    // frames, codec, quality, linear engine
fonts = dict()
s = projectdocscene.scene(mut d, doc, summary, how, mut fonts, ask)?
json = projectdocscene.dumps(mut d, s)?
```

`fonts` starts empty and remembers font files between scenes. In the map, `comps` holds the scenes of child projects as maps. `dumps` turns them into texts, as upstream does. The comment at the top of the package lists all fields.

The scene asks for what the document cannot tell, through `ask(mut d, what, v, field) -> Result<u64>`:

| `projectdocscene.Need` | `v` | Answer |
| --- | --- | --- |
| `Bias` | `{media, rate}` | nanoseconds to move the picture times of a movie by, 0 for none |
| `Surface` | `{pins}`, those with a mesh | `{pins, surfaces}`, in the same order |
| `Plates` | `{clips, media}` | `[{index, clip, source}]`, every layer in painting order |

`projectdocscene.alone` answers `Bias` with 0 and refuses the other two.

### Packing for the renderer

The scene calls these. A curve becomes a list of `{at, value, ease}`, and an effect becomes `{kind, args, curves}`.

| Function | Gives |
| --- | --- |
| `projectpackkeys.keys(mut d, v, field, low, high)` | the keys of a value, checked |
| `projectpack.source(mut d, v, field)` | a generator: `generator`, `glyph`, `gradient`, `path` or `particles` |
| `projectpack.transform(mut d, v, field, rect, duration)` | the eight curves of a clip |
| `projectpack.splits(mut d, mut rows, doc)` | joins moving paths and texts that go on across a cut |
| `projectpackfx.effects(mut d, v, field, fitted, box, luts)` | the effects of a clip |
| `projectpackfx.routes(mut d, clips, start, end)` | which matte each clip reads |
| `projectpacklayers.compile(mut d, doc, pictures, mut rows, mut places, mut ranks)` | the groups, and the painting order |

### Poses, in `projectdocpose`

| Function | Gives |
| --- | --- |
| `at(d, v, frame)` | a checked or packed curve at a frame, in single precision as the renderer reads it |
| `pose(mut d, clip, w, h, frame, groups)` | the channels of a clip, its `affine`, `corners` and `bounds`, with all its groups |
| `placement(mut d, clip, media, w, h, local)` | `Placed`: where the picture lies, how it is cropped and what is visible |
| `active(mut d, doc, summary, t, ask)` | everything on screen at frame `t`, for `inspect --at` |

`projectdocpose.Need` asks for picture times (`Starts`, `Select`) and tracking (`Mesh`, `Surface`, `Points`). The enum documents `v` and the answers. `projectdocpose.alone` refuses all of them.

These functions of other packages answer the questions, of the form `fn(mut d, v, field) -> Result<u64>`, except `look`, which has the form of `Ask`:

| Question | Answered by |
| --- | --- |
| `projectdocvalid.Ask` | `projectmedia.look` |
| `projectdocscene.Need.Bias` | `projectmedia.bias` |
| `projectdocscene.Need.Surface` | `projecttracksurface.bound` |
| `projectdocscene.Need.Plates` | `platelive.layers` |
| `projectdocpose.Need.Starts`, `Select` | `projectmedia.starts`, `projectmedia.select` |
| `projectdocpose.Need.Mesh` | `projecttracksurface.mesh` |
| `projectdocpose.Need.Surface` | `projecttrackpin.surface` |
| `projectdocpose.Need.Points` | `projecttrackfollow.points` |

`projecttrackpin.read(mut d, path)` reads the track for `projectdoccamera.camera`.

### Commands

`options` reads the words after the verb and gives a map. The other function does the work. `sample` and `camera` give the whole reply, with `ok` first. `place` gives its plan without `ok`.

| Verb | Functions | Needs from the caller |
| --- | --- | --- |
| `sample` | `projectdocsample.options(mut d, args)`, `sample(mut d, doc, summary, how, ask)` | an `ask` for `projectdocpose.Need` |
| `camera` | `projectdoccamera.options`, `trackFile(path)`, `camera(mut d, track, how)` | the track, read and checked |
| `place` | `projectopsplace.options`, `plan(mut d, doc, how, look)` | the `look` of `projectdocvalid` |

`projectdocevents.ofMedia` and `resolve` put the events of a source on the time line. `projectdocoverlay` keeps changes to the controls of a film in a take. Its caller gives a function that runs `FILM --params --json`. Nothing calls it yet: upstream uses it for live takes, and its list of films that may give one is empty.

### Samples and time

`tests/projects/` has 14 sample projects of upstream, unchanged, with their license. The tests of these packages read only those.

`tests/projectjoin` runs the packages together with the functions in the table under Poses: pins on a plane, a sheet and a clone, a camera from a track file, live plates, and movies with steady, rounded and variable times. It makes its files with `ffmpeg` and compares the pictures with `ffprobe`.

Measured on a Mac that was also busy with other builds, so these are upper bounds:

| Work on a project with 1,000 clips | Time |
| --- | --- |
| read and check, 100 sources and two effects a clip | 8 ms |
| read and check, 1,000 sources and one effect a clip | 12 ms |
| the scene of the second project | 16 ms |
| its text, 1 MB | 4 ms |

## Differences

- A text that contains the character NUL is shown by `textOf` with U+FFFD in its place. The file keeps it.
- A path with a line break is refused where another program has to be asked about it.
- A `scale_keys` whose key times overflow is an error here. Upstream stops the program.
- `projectdocsave.start` answers `not_implemented` for a `plate.take/1`. `platetake.start` takes the same inputs and opens such a take too. A `motion.take/1` is refused by both, as upstream refuses live takes.
- The scene names the hash of a font only for font collections, as upstream does on a Mac. Upstream does more on other systems.
- `ffprobe` is found through the search path and has no time limit.
- The edge distance of `sample` can differ from upstream in the last digit. Upstream uses the `hypot` of the system.
- `sample` and `place` name only the first unknown argument.
- Upstream's tests of sequences and speed ramps also check that a lookup allocates no memory. Those checks have no counterpart here.
- `apply --preflight` and the layout check of text are left to the packages that render and lay out text.

## Requests

- **The project command:** call `projecttextsvg.checked` on the plan of `place` before printing it, as upstream does with `proj_cr_check_artwork`.

## Language gaps

None beyond LANGUAGE_GAPS.md so far.
