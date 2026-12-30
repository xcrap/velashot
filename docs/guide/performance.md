# Performance capture

[Record](#record-a-take) · [Edit](#edit-a-shot) · [Two ways](#two-ways) · [What goes in](#what-goes-in) · [Follow a performance](#follow-a-performance) · [Direct a box carry](#direct-a-box-carry) · [Watch and check a take](#watch-and-check-a-take) · [What comes out](#what-comes-out) · [Limits](#limits)

`./velashot performance` turns what a person did into an animated character: a `.glb` file for games and 3D programs, and a track that films can read.

## Record a take

On macOS 14 or newer with the Xcode command line tools, use Apple Vision to capture a single full-body performance. Choose a new output directory. Either point a stationary camera at the performer or use a local movie.

```sh
./velashot performance live --seconds 8 --fps 15 -o target/live
./velashot performance live --movie rehearsal.mov --seconds 20 -o target/rehearsal
```

Only camera mode requests access. It defaults to camera 0. Use `--camera 1` for the next available device. The native preview draws a skeleton over the image. Recording starts at the first pose. Press Space to finish early or Escape to cancel. The default is 10 seconds at 15 fps. Choose 0.5–120 seconds and 10–60 fps. Short processing gaps are interpolated on the requested clock. Keep the whole body in sight.

Open the resulting `index.html` to replay the solved rig. Vision runs on this Mac. The take keeps `observations.json` for later solves, without camera images or audio. Movie mode reads from the beginning and never opens a camera. The Apple skeleton ends at the ankles and wrists. Toes are estimated from the boots with low confidence. Head center stands in for the ear pair. Live solves smooth the motion and leave floor contact untracked.

## Two ways

- **Follow** the person picture by picture with `mocap`. Use it to keep a real performance, such as a dance.
- **Direct** a new one. `segment` reduces a box carry to six moments and seven curves. `compile` then makes new steps and grips from them, for a heavier box or a tired person.

## What goes in

To bring in a performance from another tool, use one of these formats.

- **Observations,** a JSON file from a pose detector. For every picture it has 33 marks in the order of MediaPipe, or `null` when nobody was found. A mark is `[x, y, X, Y, Z, visibility]`: its place in pixels, its place relative to the hips in meters, and how sure the detector was.
- **A `.bvh` file** from a motion capture studio, with the bone names of the CMU library. It works for `segment`, and not for `mocap`, which needs a fixed camera.

To follow this guide without either, let a program make observations. Save this as `stand_in.vel` in the main folder:

```vela
// Stand-in. Writes what a pose detector would see of somebody who swings one arm,
// or of somebody who lifts a box, carries it and sets it down.
import commandscarry
import host
import num
import rig
import solvefit
import vec

const MARKS = 33

fn spot(x: f64, y: f64, away: vec.V3) -> string {
    words = stringVector()
    push(mut words, commandscarry.number(x))
    push(mut words, commandscarry.number(y))
    push(mut words, commandscarry.number(away.x))
    push(mut words, commandscarry.number(away.y))
    push(mut words, commandscarry.number(away.z))
    push(mut words, "1.0")
    return commandscarry.joined(words)
}

// A fixed camera sees 300 pixels per meter, with the floor at row 680.
fn swing(count: u64) -> string {
    bind = rig.bind()
    pairs = solvefit.landmarks()
    frames = stringVector()
    for f in 0..count {
        pose = rig.copy(bind)
        lift = num.sin(num.pi() * f64(f) / f64(count - 1))
        turn = num.pi() * 0.45 * lift * lift
        along = vec.V3(num.cos(turn), num.sin(turn), 0.0)
        for j in 5..7 {
            bone = rig.offset(j)
            rig.put(mut pose, j, vec.add(rig.at(pose, j - 1), vec.mul(along, bone.x)))
        }
        hips = rig.at(pose, 0)
        points = stringVector()
        for mark in 0..MARKS {
            from = rig.JOINTS
            for k in 0..pairs.len / 2 {
                if u64(pairs[2 * k + 1]) == mark { from = u64(pairs[2 * k]) }
            }
            if mark == 7 || mark == 8 { from = 3 }
            if from == rig.JOINTS { push(mut points, "[0,0,0,0,0,0]") } else {
                p = rig.at(pose, from)
                push(mut points, spot(400.0 + 300.0 * p.x, 680.0 - 300.0 * p.y, vec.sub(p, hips)))
            }
        }
        push(mut frames, commandscarry.joined(points))
    }
    return "{\"version\":1,\"size\":[900,720],\"fps\":24,\"frames\":" + commandscarry.joined(frames) + "}"
}

// Only the shoulders, wrists, hips and ankles, which is all that `segment` reads.
fn carry() -> string {
    frames = stringVector()
    for f in 0..211 {
        a = (f64(f) - 43.0) / 17.0
        b = (f64(f) - 166.0) / 17.0
        bend = num.exp(0.0 - a * a) + num.exp(0.0 - b * b)
        points = stringVector()
        for mark in 0..MARKS {
            y = 0.0
            away = vec.V3(0.0, 0.0, 0.0)
            if mark == 11 || mark == 12 {
                y = 170.0 + 180.0 * bend
                away = vec.V3(0.0, 0.47 - 0.17 * bend, 0.26 * bend)
            }
            if mark == 15 || mark == 16 { y = 275.0 + 264.0 * bend }
            if mark == 23 || mark == 24 { y = 319.0 + 115.0 * bend }
            if mark == 27 || mark == 28 { y = 575.0 }
            push(mut points, spot(0.0, y, away))
        }
        push(mut frames, commandscarry.joined(points))
    }
    return "{\"version\":1,\"size\":[900,720],\"fps\":30,\"frames\":" + commandscarry.joined(frames) + "}"
}

fn main() {
    if host.args() > 1 && arg(1) == "lift" { print(carry()) } else { print(swing(48)) }
}
```

```sh
./velashot run stand_in > target/swing.json
./velashot run stand_in lift > target/lift.json
```

A real `.bvh` file becomes observations with `capture`. Give the part you want in seconds:

```sh
./velashot performance capture target/walk.bvh -o target/walk.json --fps 24 --start 0.5 --seconds 2
```

## Follow a performance

Film one person from head to foot, in one take, with a camera that does not move.

```sh
./velashot performance mocap target/swing.json -o target/swing
./velashot performance mocap target/swing.json --ground --steady --viewer -o target/steady
```

The folder must be new. The answer has `detector_residual_px`: how far the character is from the marks, in pixels. The stand-in gives about 0.1 for the first and 0.2 for the second.

| Flag | What it does |
| --- | --- |
| `--viewer` | includes an offline `index.html` to play the capture and inspect joint confidence |
| `--ground` | finds when a foot stands, and keeps it on the floor |
| `--steady` | removes jitter. Fast accents get softer, so compare it with a run without it |
| `--actor` | takes the proportions of the person instead of the standard ones |
| `--camera FILE` | uses a measured camera: size, focal length, height and direction |
| `--background FILE` | takes away the movement of the camera, from a `track` of the background |
| `--identity FILE` | repairs left and right, see below |

**Left and right.** A detector sometimes confuses the two hands or feet. `fit.json` has a list `identity_review` with the pictures where that is likely. Look at them in the movie first. If they are swapped there, solve again with a repair. Save this as `target/identity.json`:

```json
{"swaps": [{"group": "wrists", "start": 10, "stop": 20}]}
```

```sh
./velashot performance mocap target/swing.json --identity target/identity.json -o target/swapped
```

`group` is `arms`, `wrists`, `legs` or `ankles`. `stop` is the first picture that is left alone. In the stand-in nothing was swapped, so this makes it worse: nine tenths of the marks were within 0.1 pixels before and are within 5.4 now. A correct repair does the opposite.

## Direct a box carry

```sh
./velashot performance segment target/lift.json -o target/lift.score.json
./velashot performance compile target/lift.score.json --all --viewer -o target/transfers
```

`segment` finds six moments: start, grasp, stand, lower, release and finish. If one is wrong, name all six as pictures:

```sh
./velashot performance segment target/lift.json --beats 2 42 70 140 165 205 -o target/marked.score.json
```

`compile --all` makes five versions: `light` (1 kg), `heavy` (20 kg), `oversized` (a box twice as large), `mini` (a person half as tall) and `exhausted`. For one of your own:

```sh
./velashot performance compile target/marked.score.json --name parcel --mass-kg 12 --fatigue .35 --distance 2.1 --tempo .93 --box-size .48 .38 .32 -o target/parcel
```

Distances and boxes are in meters. `--preset heavy` starts from a version and changes only what you add. The report beside each clip lists weak moments under `summary.suspects`. The numbers for balance and effort compare takes with each other. They say nothing about safe lifting.

## Watch and check a take

Open `target/steady/index.html` or `target/transfers/index.html` in a browser with WebGL 2. Each page contains the model, motion and player. You can move the HTML file on its own and watch offline. Drag the model to orbit, scroll to zoom, and drag the graph to scrub. Focus the graph and use the arrow keys to step one frame at a time.

A direct capture shows joint confidence. With `--ground`, the graph also shows foot contacts and sole clearance. In a carry, switch between the five takes at the same phase of the action. **Ghost** overlays the first take's skeleton. **Balance** marks the estimated center of mass. **Peak** jumps to the highest value of the selected metric, or the lowest support margin.

To change a carry, run the studio and open the local address it prints.

```sh
./velashot performance studio target/transfers
```

Change a control and choose **Compile variation**. **Export GLB** saves the animation and **Save direction** saves settings for `compile --direction FILE`. Changes stay in the page until saved. Stop the studio with Control-C.

## Edit a shot

The same controls work in the offline player and the studio.

- **Character** offers four designs on the same skeleton. Adjust the head, torso, arm armor and palette. Give the character a new name and choose **Save to library**. Browser storage can be limited to a single file or origin. Use **Save character** and **Import** to move a design between takes or computers.
- **Camera & light** offers manual orbit, wide tracking, upper body and an automatic moving shot. **Auto cam** follows the torso and frames the action as the camera moves around it. Adjust the key direction, intensities, colors, fill and backdrop.
- **Pose keyframes** edits the head, torso, arms and hands. Scrub to an exact frame, choose a joint and move an angle slider to record an offset. Unkeyed ends ease back to the original pose. Use **Set key** at zero to pin an unmodified pose. Diamonds mark edits. Jump to one in the menu, remove it or undo. Pose changes can break a grip. The source analysis and contact intervals are retained.
- **Save edit** preserves the character, light settings, camera mode and pose keys as JSON. **Load edit** restores them on the matching original take. Each take keeps its own pose keys in the tab.
- **Export GLB** bakes the character, motion, two directional lights and a tracked camera or manual snapshot into an edited clip. The sky and fill settings remain in the animation extras for the player. An unedited export retains the original GLB bytes. **Motion** writes the matching joint positions for films. Save both downloads under the same base name in a new directory and run the verifier there.

## Verify the export

To check exported motion, use Node.js 20 or later on your PATH. No npm installation is needed.

```sh
./velashot performance verify target/steady target/transfers
./velashot performance verify --tol 0.006 target/transfers/heavy.glb
```

The Khronos validator checks the GLB and Three.js plays it at the original keys and between keys. The JSON report lists failures for each clip. Keep `capture.motion` beside a direct capture so the verifier can compare every joint. For a carry it also compares contact flags if the matching `.motion` is present. The default contact tolerance is six millimeters. The command exits with 0 for success, 1 for a failed check or runtime error and 2 for invalid arguments or missing input files. You can also [check a direct capture with Godot](performance-godot.md).

## What comes out

| File | What it is |
| --- | --- |
| `capture.glb`, or `NAME.glb` | a character with a skin and a skeleton in meters, Y up. The root carries the travel |
| `capture.motion`, or `NAME.motion` | every joint for every picture, which films read |
| `capture.bvh` | the motion without a skin, in centimeters |
| `fit.json`, or `NAME.json` | how good it is, contacts of the feet, and the settings |
| `library.json` | the list of clips that `compile` made |
| `index.html` | the player for a library or capture made with `--viewer` |

Ask for the joints at any time, in nanoseconds:

```sh
./velashot performance sample target/swing/capture.motion 1000000000
```

In a film, `commandstake.load` reads a `.motion` file and `rigtake` gives the joints between two pictures. The [reference on acting](../../skills/velashot/references/acting.md) shows it.

`performance benchmark` compares a detector and a solve with marks that were set by hand. Bloodshot's four files are in `tests/performance/`:

```sh
./velashot performance benchmark tests/performance/dance.json
```

The answer gives the error in pixels and as a share of the torso, for the detector and for Bloodshot's rig. `--observations FILE` and `--fit FILE` add your own for the same pictures. The marks are rough, and the clips themselves are not here. [Its README](../../tests/performance/README.md) has the numbers.

## Limits

- **Shared skeleton.** The library changes the geometry and colors of Kite. `--mannequin`, `--motionbert` and `--motionagformer` are refused.
- **One person, one take.** `compile` knows one action, carrying a box in a straight line.
- **Test coverage.** The automated Vision test records a synthetic moving character from a movie and replays the solve. It does not open a physical camera or assess accuracy on real people.
