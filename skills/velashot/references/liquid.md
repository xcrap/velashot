# Liquid

Most liquid in films needs no solver. Take the cheapest thing that shows what you need:

| You see | Use |
| --- | --- |
| A sea or a lake from above | `wave`, with `wavefoam` for whitecaps and `wavecoast` for the shore |
| Rings on a calm surface | `waveripple` |
| Rain or drops that run down glass | `waverivulet` |
| A wet table, puddles, drips on a wall | `fluidplate`, `fluidfilm`, `fluidwet` |
| Something spilled on a floor | `fluidspill` |
| A sheet or a crown that tears | `fluidweb`, `fluidskin` |
| A river | `river`, `riverflood` and `riverview` |
| Water that splashes, pours and closes again | `liquid`, below |

[fluids.md](../../../docs/port/fluids.md) lists the calls of each.

## Splash with particles

```sh
cp skills/velashot/examples/pour.vel .
./velashot run pour --stills target/pour --at f0,f12,f30,f59 --size 480x270 --spp 24 --gpu
```

[pour.vel](../examples/pour.vel) drops a ball of water into a pool, in slow motion. The first run simulates 60 frames. With `--gpu` that took 8 seconds here, and some minutes without. The single drops fall a little differently on the GPU. The meshes stay in `target/water`, so that later runs only draw.

The steps, in this order:

1. `liquid.options()`, `liquid.size(mut o, nx, ny, nz, cell)`, and a preset: `liquid.preset(mut o, fluid.Liquid.Water)`. The box is `n * cell` meters large.
2. **`o[liquid.band] = floatBits(0.0)`** if you want a mesh from the particles. By default the solver keeps particles only near the surface, and the mesh of a pool then has no inside.
3. `liquid.world`, then liquid with `addBox`, `addBall` or `pour`, and solids with `addSolid`.
4. `liquidsolver.step(mut w, seconds)` for every frame.
5. `liquid.cloud`, then `fluidsurface.build` and `fluidsurface.surface` give a closed mesh.
6. `fluidcache.save` writes it, and `paint` loads it.

## Good defaults

- **Real sizes in meters.** Surface tension decides how a splash looks. A crown from a drop of 4 mm and one from a bucket are different things.
- `voxel` 0.6 of a cell, `reach` 1.8 cells.
- Start with 28 cells on each side, look, and only then take more. Twice as many cells for a side is 8 times the memory and more than 8 times the work.
- Show it in slow motion. A crown takes about 20 ms, which is one frame at normal speed.
- Water as a material: `roughness` 0, `ior` 1.333, `transmission` 1, `bounces` 12, and a little `sigmaA`. Give it something bright to bend, such as `lightdome.studio()`.

## Thick liquids

Honey, blood, olive oil, milk and others are presets in `fluid.Liquid`. `liquid.carreau` and `casson` set a liquid that gets thinner when it moves. `fluid.look(preset)` gives the material that belongs to it.

## Usual mistakes

- **Fine water that goes wild.** With 64 or more cells on a side and a band of particles, a splash can gain speed out of nothing. **Set `o[liquid.calm] = 1`** for such a box. The solver prints a line when it is missing. `pour` does not need it, with 28 cells and no band.
- Water in the air above the pool looks like jelly: the cells are too large for it. Take a smaller box, not only more cells.
- The film simulates again at every start: `fluidcache.has` is asked for another recipe or folder than the one that `save` used.
- Clear water in front of an even background is invisible.

## Check

Look at one frame before the contact, one during it and one long after. The level at the end has to be the level at the start plus what was added.
