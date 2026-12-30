# Deformable bodies and moving contacts

This pass tracks Bloodshot `bff3b01`. The two new solvers use Velashot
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
Set `w[hair.BEND_RATIO] = floatBits(2.0)` to double bending stiffness
along the authored cross-section axis projected onto the normal plane.
Zero and one preserve isotropic bending on both processors. The material
axis follows the root transform. For independent twist, [hairrod](rods.md)
advances the same guide worlds with an implicit Cosserat solve on the CPU.

`hair.contacts(mut w, 1.0, 0.25, 3)` enables three CPU capsule sweeps
with the actual tapered radii and a friction coefficient of 0.25.
The midpoint hash groups nearby segments. Projection distributes the
normal and Coulomb correction over the four endpoints using inverse
mass and the closest points' barycentric weights. Pins stay fixed.
`w[hair.PAIR_HITS]` counts corrections across all sweeps of the last
frame. Zero sweeps disables this path. These are discrete contacts
between different guides. Use short substeps for fast motion.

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

### Disconnected pieces in one cell

The grid also rasterizes surface crossings along all three axes. Two
surfaces in a gap narrower than the sample spacing still block a link.
A six-neighbor flood fill separates each hex into pieces. Adjacent pieces
share four corner nodes only when an unobstructed pair of inside samples
connects across their common face. This preserves independent motion even
when two pieces occupy identical Cartesian coordinates.

`w[solid.COMPONENTS]` counts the resolved connected components in a new
world. In worlds with `w[solid.SPLIT] == 1`, `w[solid.CELLS]` counts active
pieces and `solid.component(w, i)` returns the zero-based label of piece
`i`. For a bound vertex, subtract one from its first binding word to get
the piece index. Use `solid.corner(w, solid.baseOf(w, i), k)` for the
node index at corner `k` in either layout. Connectivity, component IDs
and quadrature are included in elastic checkpoints.

Split bindings use segment visibility against a surface BVH, with a
fallback to a component claimed by another vertex of the same welded
surface island in a cell containing the vertex. Unresolved detached islands
and orphan vertices stay unbound. The test with a 5 cm slab at 1 m spacing
leaves it unbound, then recovers it at 20 cm spacing. A feature must
contain a sample to acquire volume. Unlike a full winding-number method,
X parity is sensitive to overlapping or open shells.

The default solver for regular grids uses one-point Q1 hexahedra, a stable neo-Hookean
polynomial, affine-invariant hourglass stabilization and optional
Kelvin-Voigt damping. Its damped Jacobi iterations use a scalar
stiffness bound. This preserves the existing low-cost simulation path.

### Implicit Newton solver

```vela
solid.useNewton(mut w, 128, 0.00001, 2)
r = solid.step(mut w, 1.0 / 60.0)
if r.unsolved { print("unconverged solid") }
```

The arguments after the world specify maximum PCG iterations per linear
solve, relative residual tolerance and maximum frame retries. Zero CG
iterations restores the one-point path for regular grids. Split grids always
use Newton with a default of 128 PCG iterations. The regular Newton variant
integrates shear and strain-rate damping at eight Gauss points and computes
a single mean Jacobian for each cell's volumetric penalty. Regular cut cells
scale the full-cell energy by the fill fraction. In split grids each piece
integrates over its occupied octants. Full octants use their Gauss point,
partial ones use the sample centroid and empty ones contribute zero.
CPU and Metal use the same normalized volume weights and corner incidence
lists, including multiple pieces that reunite across a neighboring face.

Each backward Euler substep assembles an incremental potential in Vela
double precision. A diagonally preconditioned conjugate-gradient solve
applies its analytic tangent without materializing dense element matrices.
Negative curvature truncates the inner iteration. A direction that fails
the descent test falls back to the preconditioned negative gradient.
The solver bounds motion and backtracks with an Armijo test.
Analytic and sampled-field contacts use unilateral node penalties and
Huber-smoothed Coulomb friction relative to the moving surface. Set
`w[solid.CONTACT_K]` to a positive stiffness in N/m to override the
automatic estimate. These node samples can miss very thin boundary features.

`--gpu` moves the inner PCG solve to Metal from 64 active cells. Generated
kernels evaluate the tangent, gather partial products at nodes and apply the
preconditioner. The existing GPU reductions and CG registers carry state
between iterations, with a CPU check every 16 rounds. Newton assembly and
line search stay on the CPU. The normal single-precision GPU caveats apply.

A failed frame can restart from its original positions, velocities, time and
pending collider transforms at twice the substep count, up to 256 substeps.
The last attempt supplies the report, including actual Newton iteration
count, peak last-iteration correction speed and final Gauss-point Jacobian
range. `w[solid.PRODUCTS]`, `w[solid.REDUCTIONS]` and `w[solid.ATTEMPTS]`
count linear iterations, line-search halvings and frame attempts. Check
`unsolved` for a failed solve or inverted element.

## Contacts and processor choice

Both worlds accept `liquid` collider records through `addCollider` and
`setCollider`, including planes, balls, capsules, boxes, cylinders, cups
and gridded signed distance fields. Contact projects nodes against the
interpolated shape, with Coulomb friction and supplied surface velocities.

For a moving or deforming mesh, supply world-space start and end poses with
identical indices. The last two arguments specify the friction coefficient and the margin in metres.

```vela
collider = simcontact.collider(startMesh, endMesh, 0.4, 0.001)
avbdsolver.stepMesh(mut w, dt, collider)
```

`xpbdsolver.stepMesh`, `hair.stepMesh` and `solid.stepMesh` accept the
same collider. Combine several meshes into each pose using `mesh.join`.
A swept BVH encloses linearly interpolated triangles. For each free vertex
or node, conservative advancement locates the first contact in a substep.
A two-sided normal correction and a Coulomb slip limit use the motion
of that barycentric point. A bounded search clamps motion on exhaustion.
This CPU projection operates after the structural solve. Newton solids
can still use Metal for PCG. Cloth also uses [coupled feature contacts](meshcontact.md)
for swept edge pairs, collider vertices hitting triangle interiors and
multiple simultaneous contacts. Solids and hair use the node path.
The transient mesh belongs to the caller and must be provided again when resuming.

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
  `avbd.useBdf2(mut w, true)` enables acceleration-limited variable-step
  integration with per-vertex fallback on contact. `avbdcrimp.set(mut w,
  body, material, 0.632, 490.0, true)` selects tensile linearity, calibration
  load in N/m and Euler buckling. The extended `VSAVBDN1` checkpoint holds
  history and material parameters. The self-contact log barrier now adds
  an approach-only landing brake based on the pair's effective mass and
  increases stiffness for deep initial overlaps. Contacts retain the
  existing warm-started Coulomb multipliers.

## Simulation QA

`orient.sign` filters well-separated determinants in doubles. Near a tie,
a fixed-size base-2^18 integer expansion computes the exact orientation
of the finite binary64 inputs, including subnormal and huge coordinates.
`orient.sos` resolves coplanarity with Simulation of Simplicity minors and
welded vertex IDs. `verifyclearance` tracks edge-connected components and
uses a bounded +X parity segment on closed components. Open surfaces still
contribute unsigned distance and crossings. Segment intersection uses exact
signs and preserves the 1 micrometre flush-contact tolerance for strict hits.
`simqa` counts crossings once per pair and a nonfinite vertex once across
all three poses. Metric distances and interpolated positions remain doubles.

## Checks

Run `./velashot test hair hairvolume hairpair solid solidvirtual solidpcg elasticcodec
sweep mpmvolume avbdpanel avbdnonlinear xpbdsweep simcontact orient
verifyclearance simqa`.

The virtual-grid test separates two slabs across a 4 cm gap within a
single 1 m cell and across neighboring cells along X, Y and Z. It checks
independent skinning, impulse isolation, quadrature, thin features,
stray vertices, invalid checkpoint rejection and CPU/Metal agreement.

The Newton test checks both the directional energy derivative and the
analytic tangent against centered differences. It also compares a failed
step retried with two substeps against a fresh two-substep simulation.
On the M4 Pro, a pinned 64-cell block at Poisson ratio 0.48 converged in
three Newton iterations with 177 inner CPU products. The largest position
difference from the Metal PCG run was about 6.8e-13 m for this one step.
The hair and solid cases exercise actual Metal submissions when available.
The checkpoint tests verify exact CPU continuation, atomic failure on bad
indices and rejection of the wrong solver type.
After six frames the maximum measured CPU/Metal position differences were
0.31 micrometres for the guide test and 0.039 micrometres for the pinned
block. This checks Velashot's two execution paths. Direct Bloodshot
comparisons require separate reference data.
