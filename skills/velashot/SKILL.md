---
name: velashot
description: Write, render and check Velashot films in the Vela language. Use for motion graphics, moving type, screens, 3D models, materials, lights, cameras, simulations, characters, tracking, editing, sound, music, grading, slow or noisy renders, and checks before delivery.
---

# Velashot

A film is a function from a time to a picture. `setup` prepares numbers, `paint` draws the picture at `shot.ns` nanoseconds, and `sound` returns the mix. Frames are drawn in any order and by several processes, so `paint` never remembers the frame before. Everything random takes a seed.

Start small. One thing touches another, and something changes. That gives you a pose to draw, a frame to inspect and a moment for the sound.

## From an idea to a film

Run the commands in the Velashot folder. [setup.md](../../docs/guide/setup.md) says what it needs.

1. **Search before you write.** `./velashot catalog soft shadow` finds functions by what they do, `./velashot catalog draw.disc` by name. Each hit has the signature and the place in the source. Read the comment there.
2. **Start from a film that works.** Copy the nearest [example](#the-examples) or a film from `./velashot list` to a new `NAME.vel` in the main folder.
3. **Check often.** `./velashot check NAME` compiles without a render. `./velashot frame NAME f60 target/a.png` draws one picture. `./velashot strip NAME target/s.png` shows the movement. **Open the pictures and look at them.** A film that compiles can still be black.
4. **Judge the numbers.** `./velashot verify NAME` paints every frame and measures the sound. Status 0 means that it found nothing.
5. **Render, then look at the movie itself.** `./velashot render NAME target/cut.mp4` stops at once when the layout, a 3D scene or the sound breaks a rule. Then `./velashot sheet --in target/cut.mp4 --count 8 --labels --out target/sheet.png`. Say what you looked at, and say what nobody has heard or seen yet.

## Where to read on

| Job | Reference |
| --- | --- |
| Make a first film, 2D or 3D | [first-film](references/first-film.md) |
| Plan movement, beats and springs | [direction](references/direction.md) |
| Move a figure, an arm or a face | [acting](references/acting.md) |
| Cards, diagrams, screens, drawings | [graphics](references/graphics.md) |
| Moving type, counters, captions | [type-effects](references/type-effects.md) |
| Place a camera, pull focus | [camera](references/camera.md) |
| Build a shape | [geometry](references/geometry.md) |
| Give it a surface | [materials](references/materials.md) |
| Light it | [lighting](references/lighting.md) |
| Cloth, falling things, smoke, breakage | [simulation](references/simulation.md) |
| Water, seas, drops, blood | [liquid](references/liquid.md) |
| Hits, music, levels | [sound](references/sound.md) |
| Colors and film looks | [grade](references/grade.md) |
| Noise, slow frames, render layers | [rendering](references/rendering.md) |
| Try many versions quickly | [iteration](references/iteration.md) |
| Cut, track and combine movies | [footage](references/footage.md) |
| Prove that a result is right | [qa](references/qa.md) |
| Find or fix something in the engine | [engine](references/engine.md) |

## Why a 3D picture looks wrong

| You see | Usual cause |
| --- | --- |
| Black, or very dark | Too little flux. At one unit per meter, a soft key 1.5 m away needs about 16 to 20. See [lighting](references/lighting.md) |
| Flat and gray | Only one large light. Add a thin one behind the subject, and let one side go dark |
| Grain | `traceplan.plain()` has 32 samples and no denoiser. Set `o[traceplan.denoise]` to 3 or 4, then raise `--spp` |
| Edges like paper | No bevel. Real edges catch light. See [geometry](references/geometry.md) |
| Looks like a toy | Sizes are not meters, so blur, bumps and falloff are wrong |
| Plastic | One roughness everywhere. Use a [measured material](references/materials.md) or wear |
| Glass is black | Its mesh is open, or it has too few `bounces` |
| The wall is brighter than the subject | A rim light shines backwards too. Use `light.oneSided`, or move the wall away |

## Keep these promises

- **Layout.** The stage has 960 by 540 points, whatever `--size` says. A picture has 1920 by 1080 pixels by default.
- **Time.** Nanoseconds inside a film: `clock.ms(300)`. On the command line `f90` is a frame, `1.5s` and `300ms` are times.
- **One moment, one number.** Picture, light and sound of a hit read the same value, so they move together.
- **Color.** `color.Rgb` holds linear light. `color.srgb(255, 126, 61)` and `stage.ink(...)` take the numbers of a color picker.
- **Safety.** At most three flashes in any second. `./velashot qa` counts them, see [qa](references/qa.md).
- **Honesty.** A picture that nobody opened is not checked. Say so.

## The examples

They are in [examples](examples). Copy one to the main folder to run it:

```sh
cp skills/velashot/examples/latch.vel .
./velashot strip latch target/latch.png --from f48 --to f64 --frames 8
```

| 2D and sound | 3D |
| --- | --- |
| [latch](examples/latch.vel): moves and a sound from one timeline | [still_life](examples/still_life.vel): one object, two lights |
| [card](examples/card.vel): automatic layout, a drawing, a label | [bracket](examples/bracket.vel): five ways to build a shape |
| [headline](examples/headline.vel): letters, a counter, captions | [shelf](examples/shelf.vel): materials, glass, lacquer, wet stone |
| [press](examples/press.vel): a figure that pushes a heavy button | [lamps](examples/lamps.vel): five kinds of light |
| [bars](examples/bars.vel): two bars of music and a hit | [rack](examples/rack.vel): pulling focus |
| [chart](examples/chart.vel): what a film look does to known colors | [take](examples/take.vel): a recorded movement |
| | [drape](examples/drape.vel), [topple](examples/topple.vel), [pour](examples/pour.vel): cloth, falling blocks, water |
| | [model](examples/model.vel): a model from a file, a picture on a screen |
| | [passes](examples/passes.vel): render layers |

## Vela in one minute

- Names are bound once with `x = 1` and changed with `x = x + 1`. There is no `+=`. One statement on each line.
- Buffers (`u64[]`, `vector`) hold 64-bit words. A decimal number goes in with `floatBits(x)` and comes out with `fromBits(w)`.
- A buffer argument has to be a name: write `here = mesh.identity()` first, then pass `here`. What a function changes is passed as `mut here`.
- A name that holds a buffer cannot get another buffer. Take a new name.
- Functions that can fail return a result: `r.ok`, `r.error`, `r.value`.
- Do not name a film's own function like a function of the system, such as `time`, `index`, `round`, `signal`, `stat` or `pipe`. It would replace that one for Velashot's C code, without a message. Functions in packages are safe.

More is in [engine](references/engine.md#write-vela) and in the [style guide](../../docs/guide/style.md).
