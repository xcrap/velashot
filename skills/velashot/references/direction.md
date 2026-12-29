# Direction

Plan the change first: what is there, what happens to it, what is different afterwards. Then give each part its frames.

## One timeline

Copy [latch.vel](../examples/latch.vel). It holds moves, moments and sounds in one `seq`:

```vela
import clock
import motion
import seq

fn script(mut s: vector) {
    seq.begin(mut s)
    door = seq.prop(mut s, "door", 0.0)
    seq.hold(mut s, clock.ms(300))
    // Starts where the cursor is, and leaves the cursor there.
    seq.easeTo(mut s, door, clock.ms(500), 1.0, clock.ease(clock.Curve.CubicIn))
    seq.hold(mut s, clock.ms(500))
    shut = seq.beat(mut s, "Shut")
    seq.playAt(mut s, shut, seq.tap(180.0, 0.6, 140.0, 0.0, 0.8))
    seq.springAt(mut s, door, shut + clock.ms(30), 0.96, motion.tactile())
    seq.hold(mut s, clock.ms(800))
}
```

- **Only `hold` and `seek` move the cursor on,** and `overlap` takes it back. After an `easeTo`, add a `hold` of the same length, or the next thing starts together with it.
- `seq.compile(s, mut tl)` turns the script into a list, and `seq.at(tl, 0, ns)` reads it. Properties are numbered 0, 1, 2 in the order in which you made them.
- A sound in the script is only a note. `sound` walks through `seq.sounds` and plays each one, as `latch` shows.
- `film.beat` and `film.beatAt` name the parts for `--beat`, `strip` and the viewer.

Without a timeline, `clock.ramp(t, start, duration)` runs from 0 to 1, and `clock.flash(t, at, decay)` jumps to 1 and fades.

## Choose the spacing

| What happens | Curve |
| --- | --- |
| Something falls or is pushed until it hits | `CubicIn`, `ExpoIn`. No slowing down before the hit |
| Something arrives by itself | `CubicOut`, `QuintOut` |
| A camera or a thing that is carried | `CubicInOut` |
| Something light settles after a touch | `motion.tactile()`, `snappy()`, `bouncy()` |
| Something heavy settles | `motion.weighted()`, `calm()` |

`clock.smoothstep` and `smoother` are for light, color and opacity. On a position they look like a machine.

`./velashot shot spring 480` prints when a spring arrives, how far it goes past and when it rests. `./velashot shot cue f90 --taps 4 --step 24` turns a frame into a list of times.

## Motion blur

The last number of `film.run` before the functions is how many moments are mixed into a frame. Take 8 for 2D. Take 1 for 3D, because the tracer blurs by itself when it gets two cameras or two poses. If a fast edge falls apart into copies, use `--samples 16` or `auto`.

## Close a loop

Give the last frame the pose *before* the first one, and not the same. Then compare the two ends:

```sh
./velashot run copper_relay --stills target/loop --at f0,f149
./velashot qa --seam target/loop/f0.png target/loop/f149.png
```

## Usual mistakes

- Everything moves at once, so nobody knows where to look. Start the second thing 4 to 8 frames later.
- A long ease before a hit. The hit then has no force.
- No rest after the result. Hold it for at least half a second.
- Changes that flash the whole frame more than three times a second. See [qa](qa.md#flashes).

## Check

`./velashot strip NAME target/s.png --from f48 --to f64 --frames 8` around each contact. Then look at the frame before, the frame itself and the one after it at full size.
