# Deformable bodies and moving contacts

This pass tracks Bloodshot `3ee755a`. The two new solvers use Velashot
worlds, Vela double precision on the CPU and generated single-precision
Metal kernels on Apple Silicon. They provide alternative numerical
implementations of the guide and solid workflows. Their trajectories and
state formats differ from Bloodshot's.

## Hair

```vela
w = vector()
hair.world(mut w)
first = hair.pushGroom(mut w, groom, hair.human())
liquid.write(mut w, hair.WIND, vec.V3(0.3, 0.0, 0.0))
hair.step(mut w, 1.0 / 60.0)
hair.writeGroom(w, first, 1.0 / 120.0, mut groom)
```

Each `worldgroom` guide becomes one extensible rod. Axial and flexural
compliance use fibre radius, material modulus, taper and segment length.
The position solve uses damped XPBD. The root follows `hair.setRootsRigid`,
and a tangent constraint at its first segment supplies bending resistance.
Drag couples to wind. Hold compensates a fraction of rest gravity, and
stay adds a target spring. Both shutter poses retain their v coordinates
and elliptical cross-section widths. The close pose uses the solved velocity.

A single Metal thread advances an entire rod. Crowded grooms can also
exchange momentum and resist compression through an Eulerian volume grid.

```vela
w[hair.VOLUME_SCALE] = floatBits(0.03)
w[hair.VOLUME_FRICTION] = floatBits(0.3)
w[hair.VOLUME_DAMPING] = floatBits(2.0)
w[hair.CLING] = floatBits(1.0)
w[hair.ENTRAINMENT] = floatBits(0.5)
hair.calibrateVolume(mut w)
```

All five controls default to zero. Set `hair.CELL_SIZE` in metres to
override automatic spacing. Calibration captures per-segment occupancy
in the current pose and sets `hair.CALIBRATED`. It reduces initial pressure
in a dense style. Adding a groom clears the flag. Each substep deposits
segments weighted by fibre volume and child count, applies a 27-cell
binomial filter and computes CFL-limited Van Wyk pressure. Cohesion draws
loose locks together transversely. Implicit velocity coupling opposes slip,
and local mean velocity shelters the strands from ambient wind.

The CPU deposits samples in guide order. Metal can run smoothing and
pressure per cell, gathering per segment, then rod integration. Coupling
requires a round trip each substep, while uncoupled rods stay on the GPU
for the whole step. Gathering samples the segment midpoint and applies the
result to its distal node. Wind shelter uses a scalar occupancy blend.
Independent twist, anisotropic moduli, the implicit Cosserat Newton method
and discrete strand-strand contact remain outside this implementation.

## Soft solids

```vela
w = vector()
solid.fromMesh(mut w, model, solid.build(0.025))
held = solid.pinBox(mut w, low, high, true)
report = solid.step(mut w, 1.0 / 60.0)
solid.writeMesh(w, mut model)
```

`solidgrid` welds coincident vertices, optionally caps simple boundary
loops and estimates cut-cell fractions at 4 × 4 × 4 samples per hex.
Classification uses parity along X. Supply a consistently oriented closed
surface for best results. Nonmanifold rims, coincident overlaps and thin
islands can require mesh cleanup or smaller cells. `solid.unboundCount`
reports vertices with no usable trilinear binding. Mesh writeback changes
only bound positions. Recompute shading normals separately as needed.

The solver uses one-point Q1 hexahedra, a stable neo-Hookean polynomial,
affine-invariant hourglass stabilization and optional Kelvin-Voigt damping.
Each implicit iteration evaluates per-cell forces and gathers them at
nodes in a fixed order. The returned report contains the executed iteration
count, peak last-iteration correction speed and cell-center Jacobian range.
`unsolved` flags failure to reach the tolerance or inverted cells.
Iterations run to the configured count. This is damped Jacobi with a
scalar stiffness bound. The upstream mean-dilatation quadrature, virtual
node splitting, Newton/PCG, line search and adaptive subdivision remain
outside this implementation. Check the report for stiff and near-incompressible
materials and shorten the step when needed.

## Contacts and processor choice

Both worlds accept `liquid` collider records through `addCollider` and
`setCollider`, including planes, balls, capsules, boxes, cylinders, cups
and gridded signed distance fields. Contact projects nodes against the
interpolated shape, with Coulomb friction and supplied surface velocities.
Deforming triangle-mesh BVH contact is outstanding.

`elasticcodec` saves the complete Vela solver state in little-endian
`VSHAIR01` or `VSSOFT01` checkpoints. These include the current settings,
pending collider moves, root targets, rest occupancy and skin bindings.
The original render geometry remains with the caller. The decoder checks
the header, dimensions, references, node and material values, then replaces
the destination only on success. Bloodshot's binary formats differ.

```vela
data = elasticcodec.encode(w, elasticcodec.HAIR)
restored = vector()
reason = elasticcodec.decode(data, elasticcodec.HAIR, mut restored)
if reason != "" { fail(reason) }
```

Use `elasticcodec.SOLID` for a solid.

With `--gpu`, `hair.step` uses Metal from 32 guides and 256 knots, and
`solid.step` from 64 active cells. `stepOn(mut w, dt, true)` requests Metal
directly for validation. A failed submission or a nonfinite result retains
the original CPU nodes for fallback. The generated library uses temporary
buffers 0 and 1 for the world and returned state, buffer 2 for the
optional hair grid and buffer 40 for moving collider poses. Packing only
the live nodes preserves double-precision material and binding data. CPU remains the default.

Warm M4 Pro measurements in milliseconds per step, averaged over four
frames at 60 Hz following a warm-up, including transfer and reporting.
Guides have nine knots, the cube is 0.2 m wide with one face pinned, and
both use the default substeps and iterations. The coupled cases have
volume scale 0.03 and cling 1.0. These timings describe one local run and
exclude scene construction and rendering. A second run measured 48.0 ms on
Metal for 512 coupled guides, so timings can vary substantially.

| Scene | CPU | Metal |
| --- | ---: | ---: |
| 8 guides | 1.34 | 3.12 |
| 32 guides | 4.36 | 2.01 |
| 512 guides | 68.65 | 4.70 |
| 32 coupled guides | 8.57 | 4.06 |
| 512 coupled guides | 95.48 | 19.37 |
| 2³ cells | 0.44 | 0.74 |
| 4³ cells | 3.31 | 1.00 |
| 16³ cells | 207.82 | 3.80 |

## Existing solvers

- MPM reinjects the previous tensile plastic log-volume for sand before
  yield projection. Separated grains compress freely until repacked.
  The new plastic volume is bounded between one and 10,000.
- MPM and liquid retain committed collider poses. Translation and shape
  changes interpolate per substep, turns use shortest-arc slerp, and
  sweep displacement contributes to CFL sizing. CPU and Metal consume
  the same pose table. Invalid timesteps preserve pending motion.
- XPBD and AVBD interpolate moving pin targets and collider poses and
  preserve kinematic pin velocity. `xpbd.commitCollider` sets an initial
  pose immediately when constructing a stationary scene. Pending collider
  moves use the `VSXPBDS1` checkpoint extension.
- AVBD adds `pushStitch`, `setStitch`, `stitchBroken`, `pushChamber`,
  `setChamber` and `chamberVolume`. Stitches support capped tension,
  bilateral struts, self-contact filtering and one deterministic break
  per substep. Chambers require consistently wound, closed, shared-index
  shells. They support gauge pressure, sealed gas and hydrostatic fill.
  `VSAVBDS1` stores these additions. Plain cloth still uses `VSAVBD01`.
  The newer BDF2, barrier, crimp model and mesh-contact work remain separate.

## Checks

Run `./velashot test hair hairvolume solid elasticcodec sweep mpmvolume avbdpanel xpbdsweep`.
The hair and solid cases exercise actual Metal submissions when available.
The checkpoint tests verify exact CPU continuation, atomic failure on bad
indices and rejection of the wrong solver type.
After six frames the maximum measured CPU/Metal position differences were
0.31 micrometres for the guide test and 0.039 micrometres for the pinned
block. This checks Velashot's two execution paths. Direct Bloodshot
comparisons require separate reference data.
