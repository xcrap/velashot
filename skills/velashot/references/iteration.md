# Iteration

The shorter the way from a change to a picture, the better the film.

## Fast pictures

| Question | Command | Time |
| --- | --- | --- |
| Does it compile? | `./velashot check celadon` | a second |
| Is it framed well? | `./velashot frame celadon f60 target/a.png --size 480x270 --spp 8 --gpu` | under a second |
| Is the timing right? | `./velashot strip celadon target/s.png --frames 12 --size 480x270 --spp 8 --gpu` | seconds |
| How does a part move? | `./velashot run copper_relay --render target/p.mp4 --preset previs` | seconds |
| Everything at once | `./velashot run copper_relay --preview` | live |

In the preview window, drag to scrub, and press `i` for the panel that lists all keys. An agent can use a window without seeing one: `./velashot view --headless` and `./velashot viewer`, see the [guide](../../../docs/guide/films.md#steer-the-window-from-a-script).

## Turn values without editing

Give a film a parameter for each thing you are not sure about. A parameter can be a number, a time, a color, a text, a choice, a switch or a point:

```vela
import film

fn controls(mut knobs: dict, mut notes: stringVector) {
    film.time(mut knobs, mut notes, "land", 900, 300, 1800, "When it lands")
    film.tint(mut knobs, mut notes, "accent", "#ffa64d", "Color of the light")
    film.choice(mut knobs, mut notes, "side", "left", "left right", "Where it comes from")
    film.boolean(mut knobs, mut notes, "label", true, "Show the name")
}
```

```sh
cp skills/velashot/examples/card.vel .
./velashot params card
./velashot frame card f150 target/a.png --set 'title=Low water' --set accent=#ffa64d
```

`film.knob`, `whole`, `on`, `ink`, `words` and `place` read them.

## Many versions side by side

```sh
./velashot frame celadon f60 target/k1.png --set key_width=1.2 --size 480x270 --gpu
./velashot frame celadon f60 target/k2.png --set key_width=2.4 --size 480x270 --gpu
./velashot frame celadon f60 target/k3.png --set key_width=4.8 --size 480x270 --gpu
./velashot sheet --in target/k1.png,target/k2.png,target/k3.png --cols 3 --tile-w 480 --labels --out target/keys.png
```

Three versions with a clear difference teach more than ten with a small one. Change one value at a time.

## Look closer

```sh
./velashot run copper_relay --crop 380,120,120,80@f91 --out target/close.png --scale 4
./velashot run celadon --pick 960,400 --at f60 --json
```

`--crop` takes points of the stage. `--pick` says which object is under a pixel, what it is made of and which lamps reach it.

## Spend time where it counts

1. Boxes and plain gray until the movement is right.
2. One frame of each shot until light and camera are right.
3. Materials and details.
4. The whole film at half the size.
5. Final quality, once.

## Compare in a way that means something

Same frame, same size, same samples, same seed. `./velashot measure compare target/k1.png target/k2.png --json` gives the difference in numbers, and `./velashot diff target/k1.png target/k2.png --out target/d.png` shows where it is.

## A long film

`rolls` shoots a film in pieces that survive a stop, and joins them under one sound. Save this as `target/plan.json`:

```json
{
  "film": "../.build/copper_relay",
  "assets": [],
  "width": 1920, "height": 1080, "fps": 60, "frames": 150,
  "samples": 8, "degrees": 180,
  "cuts": [{"end": 90}, {"end": 150}]
}
```

```sh
./velashot build copper_relay
./velashot run copper_relay --audio-out target/relay.wav
./velashot rolls shoot target/plan.json target/parts
./velashot rolls finish target/plan.json target/parts target/relay.wav target/long.mp4
./velashot rolls inspect target/long.mp4 target/long.mp4
```

Every cut ends at a frame. A second `shoot` keeps the pieces that are already right. `finish` does not overwrite a movie. `inspect` compares a new print with one that somebody approved, here with itself.

## Usual mistakes

- A change of three things, and no idea which one helped.
- A judgment on a small or noisy picture about something small or noisy.
- Old pictures with new names. Delete `target` now and then.
