# Sound

`sound(knobs)` returns the whole mix of a film as one track. There are two ways to make it, and they can be combined.

| Need | Package |
| --- | --- |
| A hit, a tick, a whoosh at a moment | `sfx`, which writes into a track |
| Music with bars, chords and drums | `music`, which writes a score and then plays it |
| Voice, music and effects as three buses | `mix`, with ducking under a voice |
| A recording | `wav`, then `mix.addClip` |

## Put a hit on its picture

Read the time from the same value as the picture. Never type it a second time.

```vela
import clock
import film
import sfx

fn sound(knobs: dict) -> u64[] {
    land = film.knob(knobs, "land") / 1000.0
    track = sfx.track(clock.ms(2500), 48000)
    // Seconds, material, pitch, length in ms, brightness, left -1 to right 1, gain, seed.
    sfx.hit(mut track, land, sfx.metal(), 880.0, 220.0, 0.6, 0.2, 0.7, 1)
    sfx.whoosh(mut track, land - 0.25, 240.0, 300.0, 1400.0, -0.5, 0.2, 0.12, 2)
    sfx.masterClean(mut track, -20.0, -2.0)
    return move track
}
```

- `sfx.wood`, `glass`, `metal`, `bell` and `felt` are the materials of `hit`. Small things have a high pitch and a short sound.
- `tap`, `mouseClick`, `keyPress`, `pageFlip`, `lockHit` and more are finished sounds.
- Put it where it is seen: `pan` follows the place in the picture.
- From a simulation, take the contacts, as [topple.vel](../examples/topple.vel) does.

## Write a bar

```sh
cp skills/velashot/examples/bars.vel .
./velashot run bars --audio-out target/bars.wav
./velashot qa --audio target/bars.wav --spec-out target/bars.png
```

[bars.vel](../examples/bars.vel) has two bars at 120 beats a minute and a chord on the hit. At that speed a beat is exactly 30 frames.

A line such as `"..1~~~1~..3~4~.."` is one bar of 16 steps. `1` to `9` are degrees of the scale, `~` holds the note, `.` rests. For drums `x` is a hit, and a second line gives the strength of each step from `1` to `9`.

**Bars count from 1, and the last one is played too.** `1, 2` is two bars. With `0, 1` you hear only one.

## Master once

`music.bounce` and `sfx.masterClean` bring the mix to a loudness. Do that once, at the end.

| For | Loudness | Peak |
| --- | --- | --- |
| Web and social | -14 to -16 LUFS | -1 to -1.5 dB |
| A quiet film with single hits | -20 | -2 |

If the master pushes a few quiet hits up to -14, they lose their force. Leave room.

## Usual mistakes

- **A sound on frame 0.** A player may cut it, and `qa` reports `sof_chop`. Start two or three frames later.
- **Everything hits at once.** Two sounds on one frame become one loud one. Give the smaller one 30 ms.
- **Music under the hit.** Leave a gap in the pattern just before it. Silence makes it larger.
- **No end.** Let the last sound ring out, or fade it.

## Check

```sh
./velashot project landmarks target/bars.wav --rate 60 --from 0 --to 4s
```

`landmarks` lists the frames of the hits: the chord of `bars` was placed at 120 and is heard at 121. `qa` above measured loudness, peaks and clicks. How far a sound lies from its picture is in [qa](qa.md#sound). Neither can say whether it sounds good. If nobody has listened, say so. All functions are in [audio.md](../../../docs/port/audio.md).
