# Simulation

First decide what the viewer has to believe: that it is heavy, that it is brittle, that it is silk. Then simulate only that. A thing that falls once can be a curve and a contact.

## The rule for all of them

A simulation runs forward, but frames are asked for in any order. So `setup` runs it once and keeps every step, and `paint` reads the one it needs.

- **`setup` runs once in each process.** Without `--gpu` the workers share it. With `--gpu` every worker is a new process and runs it again. If it takes more than a few seconds, keep the result on disk with `fluidcache`, as [pour.vel](../examples/pour.vel) does.
- **Use a fixed step,** 1/60 or 1/120 of a second, and never the time of the frame.
- **Give the shutter two states,** one when it opens and one when it closes.

## Rigid bodies

```sh
cp skills/velashot/examples/topple.vel .
./velashot run topple --stills target/topple --at f0,f24,f45,f70 --size 960x540 --gpu
./velashot run topple --audio-out target/topple.wav
```

[topple.vel](../examples/topple.vel) rolls a ball into six blocks. `rigid.bake(mut w, seconds, rate)` runs the world and returns a track. `rigid.trackTransform(track, body, seconds)` reads a pose at any time. Contacts stay in the world with their time, place and force, so the sound comes from the hits themselves.

Good defaults: density of the real thing in mass, friction 0.3 to 0.6, bounce 0.05 to 0.3. A stack needs calm blocks with a hair of space between them.

## Cloth

```sh
cp skills/velashot/examples/drape.vel .
./velashot run drape --stills target/drape --at f0,f16,f30,f60 --size 960x540 --gpu
```

[drape.vel](../examples/drape.vel) drops silk over a ball. `xpbd.cloth("silk")` has measured stiffness and weight, and there are more names in [cloth.md](../../../docs/port/cloth.md). `xpbd.addCollider` takes a shape with its place, friction for sliding and for holding. Keep the drawn ball a few millimeters smaller than the collider, or it pokes through. `xpbdtear` rips cloth, `xpbdtailor` sews it, and `xpbd.wind` moves it.

## Break things

```vela
import fracture
import fracturecleave
import vec

fn pieces(mut f: vector, count: u64) {
    solid = vector()
    fracturecleave.box(mut solid, vec.V3(0.2, 0.3, 0.02))
    o = fracture.options(count, 7)
    // More and smaller pieces near the point that was hit.
    fracture.aim(mut o, vec.V3(0.02, 0.05, 0.01), 0.06, 0.7)
    fracture.shatter(mut f, solid, o)
}
```

`fracture.meshOf(f, i)` gives the mesh of a piece and `hullOf` the same for `rigid.hull`. `fractureglue` holds the pieces together until a force breaks them. For hollow things take `fractureshell`, for dust and splinters `fracturespall` and `pyrodust`.

## Particles, smoke and fire

| Need | Package |
| --- | --- |
| Sparks, rain, confetti | `particleemit.burst` or `trail`, then a cloud of balls |
| Soft smoke, steam | `particlebillow`, or `pyrofield` without a simulation |
| Dense smoke lit by lamps | `pyroair` with `tracesmoke` |
| A fire | `pyrofire`, `pyroflame` and `tracefire` |
| Lightning | `pyroarc` |
| Sand, snow, mud | `mpm`, `sand` |

[matter.md](../../../docs/port/matter.md) has the calls in their order. These solvers run on the processor. With `--gpu`, fires, plumes, the light in dense smoke and steam, the impacts of `tracesmokeburst`, large clouds of sprites, rivers and [liquids](liquid.md) use the GPU. Cloth, falling things, breakage, sand and snow do not. `--scout` skips them, so that you can look at the staging first.

## Usual mistakes

- **Everything too large.** A block of 1 m falls slowly on screen, one of 10 cm quickly. Get the size right before you touch gravity.
- **Nothing stands before the event.** Show the calm for ten frames first.
- **The same seed for two things that should differ,** or a seed from a clock. Give each thing a number.
- **A recipe that did not change.** `fluidcache` returns old frames for an old text. Change it together with the numbers.

## Check

Look at the frames around the first contact, one by one. Nothing may sink in, jump or tremble at rest. Run the film twice with `--frame-hashes`, and the numbers have to be the same.
