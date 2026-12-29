# Lighting

```sh
cp skills/velashot/examples/lamps.vel .
./velashot run lamps --stills target/lamps --at 0ms,1000ms,2000ms,3000ms,4000ms --size 960x540 --gpu
```

[lamps.vel](../examples/lamps.vel) lights one ball in five ways, one for each second.

## Pick a source

| You want | Call | Numbers that work for a subject of 20 cm |
| --- | --- | --- |
| Soft light with a gentle edge | `light.silk` | 0.9 m wide, 1.6 m away, flux 16 |
| A clear shadow | `light.area`, small | 0.12 m, the same flux |
| An edge out of the dark | `light.area`, thin, behind the subject | 0.1 by 0.8 m, flux 5, then `light.oneSided` |
| A stripe in a shiny surface | `mesh.aimHighlight` gives the place of the lamp | 0.08 by 0.9 m, flux 6 |
| A cone from above | `light.spot` with `light.beam` | power from `light.radianceAtAim` |
| Sun | `light.sun(mut d, direction, 0.27, color)` | color 3.2 2.9 2.4 |
| Light from all around | `lightdome.studio()` or `day()`, then `lightdome.add` | 0.3 to 0.6 |
| Outdoor light from a photo | `lightday.load` reads a `.hdr`, `split` takes its sun out, `shine` adds that as a light | |
| A plain dim room | `traceplan.setColor(mut o, traceplan.sky, 0.02, 0.022, 0.026)` | |

**Flux stays when the size changes.** A lamp of half the width gives the same amount of light, with a harder shadow and a brighter reflection. So first choose the size for the shadow, and then the flux for the brightness. At twice the distance you need four times the flux.

## Three lights are enough

1. **Key.** Large, from the side and above. One side of the subject stays darker.
2. **Rim.** Thin and behind, so that the edge parts from the background.
3. **Fill.** An eighth of the key, in the other color direction: a cool one for a warm key.

Add nothing until you can say what it shows. `light.kelvin(3200.0)` gives the color of a warm lamp.

## Air

`traceplan.fogDensity` fades things with distance, and is cheap. `traceplan.airScatter` makes beams of light visible, and needs more samples. Without a beam or a strong light behind, fog only makes the picture gray.

## Control one thing

- `light.group(mut d, id, 0..7)` gives each lamp its own render layer, see [rendering](rendering.md#layers).
- `light.gloss(mut d, id, 0.0)` keeps a lamp out of reflections.
- `light.show(mut d, id, 0)` hides a lamp from everything and keeps its light. `light.ignore` lets its light pass one group of objects.
- `packages/tracereveal` slides a light across a thing to uncover it.

## Usual mistakes

- **The rim is brighter than the subject.** Take a third of the key.
- **A panel lights the wall behind it.** Panels shine from both sides.
- **Everything is lit.** Without a dark part there is no shape.
- **Glow hides the exposure.** Judge the light with `studio_neutral` or with `grade.cinemaBy`, and add the look last.

## Check

Turn off all lamps but one and look at each alone. Then `./velashot measure probe target/lamps/f0.png --at 0.5,0.6` prints the brightness of a point. A white shirt or paper should keep its detail.
