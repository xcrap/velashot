# Footage

The [editing guide](../../../docs/guide/editing.md) cuts two movies together, step by step. This page says when to use what.

## Where to do it

| You want | Use |
| --- | --- |
| Cuts, titles, sound and effects on real movies | a **project**: `./velashot project` |
| A scene of Blender in a project | `stream_plate`, see the [guide](../../../docs/guide/editing.md#live-pictures-from-blender) |
| A movie as part of a drawn scene | a **film** with `stagetrunk.addMovie` or `mediaplane` |
| Something of a film in a project | render the film first, or name it as a source |

## Look before you cut

```sh
./velashot render copper_relay target/shot.mp4
./velashot project probe target/shot.mp4
./velashot sheet --in target/shot.mp4 --count 8 --tile-w 320 --labels --out target/sheet.png
./velashot frames target/shot.mp4 --around f90 --out target/around.png
```

Check the rate first. A project has one, and every clip is read at that rate.

## Make the edit

Write a list of operations and let `apply` check them. Never write a project by hand, and never change one while a preview has it open.

```sh
./velashot project init target/shot.mp4 --rate 60 --size 1920x1080 -o target/film.json
./velashot project schema --section ops --pretty
```

Save this as `target/title.json`:

```json
[
  {"op": "generate", "id": "words", "source": {"type": "text", "text": "Contact", "size": 72}},
  {"op": "add", "clip": {"id": "title", "src": "words", "at": 90, "in": 0, "duration": 50, "track": 2, "transform": {"ty": -200}}}
]
```

```sh
./velashot project apply target/film.json --ops target/title.json --dry-run
./velashot project apply target/film.json --ops target/title.json -o target/titled.json
./velashot project still target/titled.json --at 100 -o target/titled.png
./velashot project render target/titled.json -o target/titled.mp4
```

## Follow something

| What | How |
| --- | --- |
| A sign, a screen, a logo on a wall | `./velashot track --model homography`, then `pin` |
| A print on cloth or skin | `--model surface`, see the [cloth guide](../../../docs/guide/cloth.md) |
| A face or a ball, to zoom in on it | `project follow` |
| A shaky shot | `project stabilize` |
| A camera for 3D things | `project solve-camera` |

Mark a rectangle that keeps its texture and has nothing in front of it. Read the `status` of every frame before you use a track. A pinned thing also needs the blur, the grain and the light of the shot, or it looks like a sticker.

## Clean up

`project match` brings the light of two shots together, `qualify` changes one color, `clone` covers an object, `occlude` and `holdout` put a person in front of a title.

## Usual mistakes

- **A dissolve between two parts of one file.** It needs two sources, and spare frames on both sides.
- **An output that exists** is refused. `--replace` overwrites it.
- **A mix of rates.** 24, 25 and 60 frames in one project repeat or drop pictures.
- **Edits against an old state.** Send the `revision` as `base`.

## Check

Look at the frame before and after each cut, and at the first and last frame of each title. Then `./velashot project validate FILE.json --preflight`, and open the finished movie with `sheet`.
