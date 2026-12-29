# Cloth and other moving surfaces

[Make a shot](#make-a-shot) · [Track the surface](#track-the-surface) · [Put a print on it](#put-a-print-on-it) · [Folds, shadows and finishes](#folds-shadows-and-finishes) · [Hands in front](#hands-in-front) · [The track file](#the-track-file)

This guide puts a print on cloth that moves in a movie. `track` follows the surface, and a project pins the artwork to it. To simulate cloth instead, see the [simulation reference](../../skills/velashot/references/simulation.md).

## Make a shot

Use your own movie, or make one. Save this as `banner.vel` in the main folder. It films a printed cloth that drifts and waves:

```vela
// Banner. A printed cloth drifts and waves, as footage to track.
import canvas
import clock
import color
import film
import num

const SIDE = 9

fn controls(mut knobs: dict, mut notes: stringVector) {}

fn assets() -> u8[] { return heap(0) }

fn setup(knobs: dict, asset: u8[]) -> u64[] { return array(0) }

// Smooth spots, a few points wide, that never repeat.
fn spots(x: f64, y: f64) -> f64 {
    cx = num.floor(x / f64(SIDE))
    cy = num.floor(y / f64(SIDE))
    u = x / f64(SIDE) - cx
    v = y / f64(SIDE) - cy
    u = u * u * (3.0 - 2.0 * u)
    v = v * v * (3.0 - 2.0 * v)
    a = num.unit(num.hash2(u64(cx + 1000.0), u64(cy + 1000.0)))
    b = num.unit(num.hash2(u64(cx + 1001.0), u64(cy + 1000.0)))
    c = num.unit(num.hash2(u64(cx + 1000.0), u64(cy + 1001.0)))
    d = num.unit(num.hash2(u64(cx + 1001.0), u64(cy + 1001.0)))
    return (a + (b - a) * u) * (1.0 - v) + (c + (d - c) * u) * v
}

fn paint(rig: u64[], asset: u8[], shot: film.Shot, mut c: u64[]) {
    s = clock.secs(shot.ns)
    points = fromBits(c[2]) / f64(c[0])
    for row in 0..c[1] {
        for column in 0..c[0] {
            x = (f64(column) + 0.5) * points
            y = (f64(row) + 0.5) * points
            // Where this point of the cloth was at rest.
            restX = x - 24.0 * s - 5.0 * num.sin(y / 60.0 + 2.0 * s)
            restY = y - 6.0 * s - 4.0 * num.sin(x / 80.0 - 2.5 * s)
            tone = 0.08 + 0.5 * spots(restX, restY)
            at = 8 + (row * c[0] + column) * 3
            c[at] = floatBits(tone)
            c[at + 1] = floatBits(tone * 0.92)
            c[at + 2] = floatBits(tone * 0.78)
        }
    }
}

fn finish(rig: u64[], mut c: u64[]) {}

fn sound(knobs: dict) -> u64[] { return array(0) }

fn main() {
    film.run("Banner", clock.ms(2000), 30, 4, controls, assets, setup, paint, finish, sound)
}
```

```sh
./velashot render banner target/banner.mp4 --size 960x540
```

## Track the surface

Pick a clear picture and a rectangle that stays on the cloth. Here that is picture 30, and 300 by 240 pixels from the point 330, 150:

```sh
./velashot track --input target/banner.mp4 --to 60 --reference 30 --model surface --grid 9 --roi 330,150,300,240 > target/mesh.json
```

- `--from` is the first picture and `--to` the first one that is left out.
- `--reference` is the picture on which you chose the rectangle. The tracker works from there in both directions.
- `--roi X,Y,W,H` is in pixels of the movie as it is stored. For a surface, both sides must be at least 128.
- `--grid 9` places 9 by 9 points on the cloth. `5` is steadier and follows less.

Check the result before you use it. Every frame has a `status`:

```sh
python3 -c "import json, collections; print(collections.Counter(f['status'] for f in json.load(open('target/mesh.json'))['frames']))"
```

This shot gives 59 frames `tracked` and one `reference`. A `lost` frame has a reason, such as `texture` when the cloth is too plain or `fold` when it covers itself. The tracker does not find a lost surface again. Start a second track after the gap.

Other models follow simpler things:

| `--model` | For |
| --- | --- |
| `translation`, `similarity`, `affine` | something small, or flat and facing the camera. `similarity` is the default |
| `homography` | a flat thing in perspective, such as a sign or a screen. `--recover` and `--adaptive` make it hold on for longer |
| `surface` | cloth, paper and skin |
| `cylinder` | a round wall or a can, with `--wall` |

## Put a print on it

Make a project of the size of the movie:

```sh
./velashot project init target/banner.mp4 --rate 30 --size 960x540 -o target/shirt.json
```

Save this as `target/print.json`. `rect` is the rectangle of the track, and `pin` ties the clip to it:

```json
[
  {"op": "generate", "id": "art", "source": {"type": "text", "text": "VELA", "size": 96, "color": "#b01818"}},
  {"op": "add", "clip": {
    "id": "print", "src": "art", "at": 0, "in": 0, "duration": 60, "track": 1,
    "rect": [330, 150, 300, 240], "blend": "multiply",
    "pin": {"path": "mesh.json", "plate": "clip1", "loss": "hide"}
  }}
]
```

```sh
./velashot project apply target/shirt.json --ops target/print.json -o target/printed.json
./velashot project validate target/printed.json --preflight
./velashot project render target/printed.json -o target/printed.mp4
./velashot sheet --in target/printed.mp4 --count 4 --tile-w 480 --cols 2 --out target/look.png
```

- The artwork can be a title, a picture, an SVG or a movie. The whole rectangle of the clip is stretched over the tracked patch, so give both the same shape.
- `plate` names the clip with the movie. Then the print stays on it when you trim or slow down the clip.
- `loss` says what happens on lost frames: `hide` the print, `hold` its last place, or stop with an `error`.
- `blend: multiply` lets the weave show through.
- `project inspect target/printed.json --at 5` shows the mesh and how sure the tracker was at each point.

The track knows nothing about the artwork. Change the print as often as you like without tracking again.

## Folds, shadows and finishes

A track may contain a `cloth` section with fine folds, light and shadow for every frame. Then the pin takes more settings:

```json
{
  "path": "cloth.json",
  "plate": "clip1",
  "loss": "hide",
  "cloth": {"deformation": 0, "shading": 1, "occlusion": 0},
  "material": {"finish": "embroidery", "strength": 1, "light": -135, "scale": 1}
}
```

`track` does not write that section, and neither Velashot nor Bloodshot has a command that bakes it. It has to come from your own program. A track without it accepts neither `cloth` nor `material`.

| Setting | From 0 to 1 | Without it |
| --- | --- | --- |
| `deformation` | how far fine folds move the print | 1 |
| `shading` | how much the light of the cloth falls on it | 1 |
| `sheen` | gloss | 0 |
| `occlusion` | how much the cloth hides it where it folds over | the same as `deformation` |
| `relief` | whether vinyl and foil reflect the folds or only the light | 1 |

| `finish` | Looks like |
| --- | --- |
| `ink` | screen print with a fine weave |
| `embroidery` | satin stitches with a raised edge |
| `vinyl` | smooth, with a soft reflection and a bright edge |
| `foil` | metal under studio lamps. Use amber artwork for gold |

`light` turns the lamp, in degrees clockwise from the right of the artwork. `scale` makes threads and edges larger, from 0.5 to 3.

## Hands in front

When a hand passes in front of the print, cut it out with a matte: a movie that is white where the cloth is visible and black where something covers it. Put it on the timeline in step with the shot, and name it in the clip of the print:

```json
{"op": "set", "id": "print", "fields": {"matte": {"clip": "mask", "mode": "luma"}}}
```

With a matte, set `occlusion` to 0. Otherwise the print is cut twice.

## The track file

`track --model surface` writes JSON with `version` 1. Other programs can read it, and you can correct points by hand.

| Field | What it holds |
| --- | --- |
| `width`, `height` | size of the movie |
| `from`, `to`, `reference_frame` | the tracked pictures and the one it started on |
| `grid` | `cols`, `rows` and `reference`, the points on the reference picture, row by row from the top left |
| `frames` | for every picture `status`, `reason`, `vertices` (the points, or null when lost) and `confidence` for each point |
| `cloth` | optional, see above |
| `depths` | optional: a depth from 0 to 1 for every point, larger is nearer. With it the mesh may overlap itself |

Limits: 2 to 17 points a side, 2 to 10,000 pictures and 64 MB for a file. [finish.md](../port/finish.md) has the functions that read it.
