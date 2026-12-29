# Films

[The films here](#the-films-here) · [Look at a film](#look-at-a-film) · [Render](#render) · [Change it without editing](#change-it-without-editing) · [Write your own](#write-your-own) · [Check it](#check-it) · [Parameters of every kind](#parameters-of-every-kind) · [Boxes that find their own place](#boxes-that-find-their-own-place) · [Render on several Macs](#render-on-several-macs) · [Steer the window from a script](#steer-the-window-from-a-script) · [Render layers](#render-layers)

Run the commands in the Velashot folder after [setup](setup.md).

## The films here

| Film | What it is | Length |
| --- | --- | --- |
| [copper_relay](../../copper_relay.vel) | One contact drives a lamp and the sound. 2D, and the best one to read first | 2.5 s |
| [celadon](../../celadon.vel) | A camera rises over a glazed cup. Path-traced 3D, silent, with four parameters | 2 s |
| [release_day](../../release_day.vel) | A code window, a terminal, a dialog and a chart, all from ready parts | 7 s |
| [fur_detail](../../fur_detail.vel) | 12,288 hairs on a ball. A test picture, made for `--size 320x240` | 1 s |
| [write_it_plain](../../write_it_plain.vel) | Type, 3D and music about the Vela language | 40 s |

A film is one file, `NAME.vel`, in the main folder. `./velashot list` shows them all.

## Look at a film

```sh
./velashot frame copper_relay f92 target/contact.png
./velashot strip copper_relay target/strip.png
./velashot strip copper_relay target/closer.png --from f80 --to f100 --frames 8
./velashot beats copper_relay target/beats
./velashot run copper_relay --crop 1500,440,220,200@f92 --out target/crop.png --scale 3
```

- A time is a frame (`f92`), seconds (`1.5s`) or milliseconds (`300ms`).
- `frame` draws one picture exactly as in the movie, with its motion blur. Add `--samples 1` for a sharp one.
- `strip` puts frames side by side with their times. It is the quickest way to judge a movement.
- `beats` draws the start of every named part and the middle of it.
- `--crop X,Y,W,H@TIME` enlarges a part of a frame. The numbers are pixels of the full frame.

To play and scrub it, open a window. The panel on the right has a slider for every parameter and lists the keys:

```sh
./velashot run copper_relay --preview
./velashot view
```

`view` opens every film, and also pictures, EXR files, movies and glTF files. `--preview-shot FILE.png` saves a picture of the window without opening it.

## Render

```sh
./velashot render copper_relay target/copper_relay.mp4
./velashot run copper_relay --render target/part.mov --preset prores --from f60 --to f120
./velashot run copper_relay --render target/small.mp4 --preset draft
./velashot run copper_relay --audio-out target/relay.wav
```

Before the first frame, Velashot checks the layout, the 3D scenes and the sound. A mistake stops the render with "pre-render verify failed", and `./velashot verify FILM` shows every finding. The sound must lie between -24 and -12 LUFS, with a true peak below -1 dBTP. `--no-verify` renders anyway.

The file name decides the format: `.mp4`, `.mov`, `.webm` or `.gif`. `--to` is the first frame that is left out. A preset sets the rest:

| Preset | What it writes |
| --- | --- |
| `master`, `social-x`, `print` | H.264 at 1920 by 1080 and 60 frames a second, high quality |
| `master-10bit` | the same size as 10-bit HEVC, for smooth gradients |
| `prores` | ProRes 4444, for editing in another program |
| `web-vp9` | VP9 in a `.webm` file |
| `draft` | half the size at 30 frames a second, without motion blur |
| `previs` | half the size at 12 frames a second, to judge timing |

Useful flags:

| Flag | What it does |
| --- | --- |
| `--size 960x540`, `--fps 30` | size and rate of the movie. The stage stays 960 by 540 points |
| `--samples 16` or `auto` | moments that are mixed into one frame for motion blur |
| `--gpu`, `--spp 32` | trace 3D on the GPU, and how many light paths each pixel gets |
| `--temporal-merge 1` or `2` | share the light of 3D frames with one or two on each side. See below |
| `--resume` | keep the frames that are done after a stop |
| `--chunk 1/2` | only the first of two parts. Parts meet every 60 frames, so a short film has few |
| `--frame-hashes` | print a checksum of every frame, to prove that two renders are equal |
| `--transparent` with `--format prores4444` | keep the background transparent, for films that leave it empty |

`./velashot run copper_relay --help` lists every flag.

**Against noise in 3D, raise `--spp` first.** `--temporal-merge` averages each frame with its neighbors, moved to where their surfaces are now. It calms the shimmer of parts that stand still, but it costs time as well. One frame of Celadon at 480x270 on the CPU, against a picture with 256 samples:

| Run | Seconds | Error (PSNR, higher is better) |
| --- | --- | --- |
| `--spp 8` | 2.1 | 43.8 dB |
| `--spp 8 --temporal-merge 2` | 10.5 | 44.0 dB |
| `--spp 40` | 4.5 | 50.3 dB |

In a longer range the neighbors are used again, so merging costs about half as much again as the plain render. It is worth a try for a slow scene on the CPU whose still parts shimmer. With `--gpu`, more samples were better and faster. Soft shadows that move lag a little, and glass and lamps in view keep their own noise.

## Change it without editing

A film can offer parameters. `params` lists them with their limits, and `--set` changes one for this run:

```sh
./velashot params celadon
./velashot frame celadon f60 target/cup.png --set glaze=0.4 --set key_x=-1 --gpu
```

Save several as `target/look.json`:

```json
{"glaze": 0.6, "key_width": 4.8}
```

```sh
./velashot params celadon --params-json target/look.json
./velashot render celadon target/look.mp4 --params-json target/look.json --set glaze=0.3 --size 960x540 --gpu
```

`--set` wins over `--params-json`, which wins over the variable `BLOODSHOT_PARAMS`. `--set land=+200ms` moves a time relative to its value. A value outside the limits is refused.

## Write your own

Save this as `landing.vel` in the main folder:

```vela
// Landing. A coin drops onto a line, and the sound comes from the same moment.
import canvas
import clock
import color
import draw
import film
import font
import sfx

const LENGTH = 2500

fn controls(mut knobs: dict, mut notes: stringVector) {
    film.control(mut knobs, mut notes, "land", 900.0, 300.0, 1800.0, "When the coin lands, in milliseconds")
    film.control(mut knobs, mut notes, "glow", 1.0, 0.0, 1.0, "How bright the line lights up")
    film.beat(mut notes, "Fall", 0.0)
    film.beatAt(mut notes, "Land", "land")
    film.action(mut notes, "land", 500.0)
}

fn assets() -> u8[] { return font.system() }

fn setup(knobs: dict, face: u8[]) -> u64[] {
    rig = array(2)
    rig[0] = clock.ms(u64(film.knob(knobs, "land")))
    rig[1] = floatBits(film.knob(knobs, "glow"))
    return move rig
}

fn paint(rig: u64[], face: u8[], shot: film.Shot, mut c: u64[]) {
    land = rig[0]
    fall = clock.ramp(shot.ns, land - clock.ms(300), clock.ms(300))
    lit = clock.flash(shot.ns, land, clock.ms(500)) * fromBits(rig[1])
    canvas.fill(mut c, color.srgb(16, 18, 21))
    line = color.mix(color.srgb(71, 75, 80), color.srgb(255, 151, 76), lit)
    draw.panel(mut c, 280.0, 340.0, 400.0, 3.0, 1.5, line, 1.0)
    draw.disc(mut c, 480.0, 120.0 + 200.0 * fall * fall, 20.0, color.srgb(246, 240, 218), 1.0)
    font.write(mut c, face, "Landing", 430.0, 380.0, 24.0, color.srgb(246, 240, 218), 1.0)
}

fn finish(rig: u64[], mut c: u64[]) {}

fn sound(knobs: dict) -> u64[] {
    track = sfx.track(clock.ms(LENGTH), 48000)
    sfx.harmonicTick(mut track, film.knob(knobs, "land") / 1000.0, 440.0, 0.0, -14.0)
    sfx.masterClean(mut track, -21.5, -2.5)
    return move track
}

fn main() {
    film.run("Landing", clock.ms(LENGTH), 60, 8, controls, assets, setup, paint, finish, sound)
}
```

```sh
./velashot check landing
./velashot frame landing 900ms target/landing.png
./velashot strip landing target/landing-strip.png --around land --frames 8
./velashot render landing target/landing.mp4
```

What each part does:

- **`controls`** declares the parameters. `film.beat` names a part of the film. `film.beatAt` starts a part at the time that a parameter holds. `film.action` says that `land` starts something that lasts half a second.
- **`assets`** loads a file once. Here it is the system font.
- **`setup`** runs once and returns numbers for every frame. Do heavy work here: build meshes, measure text, run a simulation.
- **`paint`** draws the picture at `shot.ns` nanoseconds. It must not remember anything from the frame before, because frames are drawn in any order and by several processes.
- **`finish`** grades the finished frame, and **`sound`** returns the mix. Both may do nothing.
- **`film.run`** takes the title, the length, the frame rate and the number of moments per frame for motion blur.

The coin, the light and the sound all read the same parameter, so they stay together when it moves:

```sh
./velashot run landing --render target/late.mp4 --around land --pad 250ms --set land=1200
./velashot run landing --render target/beat.mp4 --beat Land
```

`--around` renders only the action that a parameter starts, with a margin on both sides. `--beat` renders one named part.

To find a function, search for it by what it does or by name:

```sh
./velashot catalog soft shadow
./velashot catalog draw.disc
```

The [skill for agents](../../skills/velashot/SKILL.md) goes further: 3D, screens, type, simulations and sound.

## Check it

```sh
./velashot verify landing
./velashot scout celadon
```

- `verify` paints every frame and measures the mix. It finds pixels that are not a number, pictures that flash for one frame, and sound that clips. When a film draws with `packages/stage`, as `release_day` does, it also finds text that is cut off, overlaps or is hard to read. Status 0 means that nothing was found.
- `scout` says where a marked subject is in the frame, how close it comes to the edge and where it moves fastest. The film marks it with `film.subject`.

To notice later that a picture has changed, record the beats of a film and compare them:

```sh
./velashot golden landing --update
./velashot golden landing
```

The first line writes `goldens/landing.txt`. The second draws the beats again and ends with status 1 when one is different.

## Parameters of every kind

`film.control` takes a number. These functions take something else, and `--set` checks what it gets:

| Call in `controls` | On the command line | Read it with |
| --- | --- | --- |
| `film.control`, `film.float` | `--set glow=0.4` | `film.knob` |
| `film.integer` | `--set seats=12` | `film.whole` |
| `film.time` | `--set land=1200ms`, `--set land=+200ms` | `film.knob`, in milliseconds |
| `film.boolean` | `--set label=false` | `film.on` |
| `film.tint` | `--set accent=#ffa64d` | `film.ink` and `film.inkAlpha` |
| `film.label` | `--set 'title=Low water'` | `film.words` |
| `film.choice` | `--set side=left` | `film.words` |
| `film.point` | `--set lamp=[0,1.5,2]` | `film.place` |

```vela
import film
import vec

fn controls(mut knobs: dict, mut notes: stringVector) {
    film.label(mut knobs, mut notes, "title", "High water", 1, 40, "The large line")
    film.tint(mut knobs, mut notes, "accent", "#ffa64d", "Color of the curve")
    film.choice(mut knobs, mut notes, "side", "left", "left right", "Where the label stands")
    film.boolean(mut knobs, mut notes, "label", true, "Show the label")
    film.integer(mut knobs, mut notes, "seats", 14, 1, 99, "", "How many seats")
    film.time(mut knobs, mut notes, "land", 900, 300, 1800, "When it lands")
    film.point(mut knobs, mut notes, "lamp", vec.V3(0.0, 1.5, 2.0), -5.0, 5.0, "m", "Where the lamp hangs")
}
```

The numbers are the lowest and highest value, and for a text its length in bytes. [card.vel](../../skills/velashot/examples/card.vel) uses some of them:

```sh
cp skills/velashot/examples/card.vel .
./velashot params card
./velashot frame card f150 target/card.png
./velashot frame card f150 target/other.png --set 'title=Low water at the pier' --set accent=#ffa64d --set label=below
```

`paint` gets the result of `setup` and not the parameters. The film shows how the title and the color travel there.

## Boxes that find their own place

`packages/stagelayout` arranges boxes and text in rows, columns, stacks and grids, as a web page does. A longer title then makes a larger card, and moves what comes after it:

```vela
import stage
import stagelayout

fn card(mut s: vector, title: string, detail: string) {
    white = stage.ink(240, 241, 245, 1.0)
    v = vector()
    stagelayout.column(mut v, 8.0)
    stagelayout.size(mut v, stagelayout.fixed(340.0), stagelayout.hug())
    stagelayout.pad(mut v, 24.0, 22.0)
    stagelayout.panel(mut v, 20.0, stage.ink(38, 41, 50, 1.0))
    stagelayout.write(mut v, title, stage.style(26.0, stage.SEMIBOLD, white))
    stagelayout.write(mut v, detail, stage.style(15.0, stage.REGULAR, white))
    stagelayout.end(mut v)
    stagelayout.show(mut v, mut s, stage.rect(100.0, 80.0, 760.0, 400.0))
}
```

A size is a number of points, `fill()`, `share(2.0)` of what is left, or `hug()`, which is as large as the content. The tree is built anew for every frame, so any number in it can move. `card` above draws its curve into a box of such a layout. [stage.md](../port/stage.md) lists all functions.

## Render on several Macs

`./velashot farm` shares the frames of a built film between Macs over SSH, checks every frame that comes back, tries a failed one again elsewhere, and joins the movie. With one worker it also renders on this Mac alone:

```sh
./velashot build copper_relay
./velashot run copper_relay --audio-out target/relay.wav
./velashot farm --binary .build/copper_relay --frames 0..149 --worker local --out target/frames --mux target/farm.mp4 --fps 60 --audio target/relay.wav --extra-args "--size 960x540"
```

The frames stay in `target/frames`. After a stop, the same command with `--resume` renders only the ones that are missing.

Name another Mac as `user@host:weight`. A weight of 3 gives it three times as many frames. `--dry-run` prints the plan and connects to nothing:

```sh
./velashot farm --binary .build/copper_relay --frames 0..149 --worker local --worker render@mac-01.example:3 --out target/plan --dry-run
```

The other Mac needs Apple silicon, Remote Login and your SSH key, which you set up yourself. It does not need Vela or this folder. Files that the film reads go along with `--asset` or `--auto-assets`.

**Nobody has rendered between two real Macs yet.** The tests use a stand-in for SSH. [farm.md](../port/farm.md) has the details.

## Steer the window from a script

`./velashot view` opens the window. `./velashot viewer` steers it from another terminal, a script or an agent, and answers in JSON:

```sh
./velashot view --headless copper_relay celadon > target/view.log 2>&1 &
./velashot viewer --timeout 60 ping
./velashot viewer frame 90
./velashot viewer pin 0.78 0.5 --note "Too dark"
./velashot viewer screenshot target/window.png
./velashot viewer annotations
./velashot viewer open celadon
./velashot viewer set glaze=0.4
./velashot viewer state
./velashot viewer quit
```

`--headless` works without a window on the screen. Leave it out to watch. `screenshot` waits until the picture is finished. A slow 3D frame may take longer, and the answer then says `"settled": false`: ask again. `./velashot help viewer` lists all commands, such as `compare`, `caption` and `playlist-set`.

The tests feed the windows events and compare pictures. Nobody has worked with them by hand for long.

## Render layers

A 3D film can also write what each picture is made of: color, direction, depth, object and light, as linear EXR files for a compositing program.

```sh
./velashot frame celadon f60 target/cup.png --size 960x540 --spp 32 --gpu --aov-dir target/cup
./velashot measure aov-sheet target/cup 60 target/cup-layers.png --panel-size 320
```

The files are called `f60_depth.exr` and so on. `--aov depth,normal` writes only these. `--aov-dir` works with `render` too, and then every frame has its files. Films like `celadon` have seven layers. Those that draw with `tracewide` also have the light of each lamp, the sky, mattes, positions and motion. [passes.vel](../../skills/velashot/examples/passes.vel) shows how to name the lamps, and [native.md](../port/native.md) has the full list.
