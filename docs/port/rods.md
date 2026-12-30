# Implicit Cosserat guide rods

`hairrod` advances the same guide worlds as [hair](elastic.md) with one
independent quaternion frame per segment. Use it for twisted locks, ribbon
sections or shots where segment length must stay fixed. It runs in double
precision on the CPU. `hair.step` retains its existing extensible XPBD and
Metal paths.

```vela
w = vector()
hair.world(mut w)
first = hair.pushGroom(mut w, groom, hair.human())
w[hair.BEND_RATIO] = floatBits(4.0)
frames = hairrod.bind(w, 0.4, 1.0)

// Once per frame, after any calls to hair.setRootsRigid.
hairrod.step(mut w, mut frames, 1.0 / 60.0)
hairrod.writeGroom(w, frames, first, 1.0 / 120.0, mut groom)
```

Bind after loading all guides in their rest pose, before animating the
roots. Preserve both `w` and `frames` from step to step. Adding or removing
guides, changing section properties or switching solvers requires a fresh
binding. `elasticcodec` saves the world only. A complete continuation also
needs the separate frame buffer. `hairrod.frame(w, frames, guide, knot)`
returns the clamp orientation at knot zero or the incoming segment frame
elsewhere. `hair.place` and `hair.speed` still give the centers and velocities.

`bind` takes Poisson's ratio in [-0.4, 0.499] and a positive multiplier on
the Saint-Venant torsional stiffness. At 1, shear modulus is E / (2(1 + ν)).
The area-equivalent radius in `hair.Spec` is √(ab) for semi-axes a and b.
`hair.BEND_RATIO` is (a/b)². Its default of zero selects a circular fibre.
A ratio of 4 makes the first material direction twice as wide as the second
while keeping mass per metre fixed. The first direction starts at the root
section's side axis and follows the rest centerline by parallel transport.
The angular velocity extrapolates the close-shutter orientation. Export
retains each section's widths and aligns the frame to the smoothed tangent.

## Integration and limits

The solver follows Bloodshot `bff3b01`'s `sim/hair/strand.blood` and
`block6.blood`, adapted from Physika under the [MIT license](../../LICENSE.third-party.md).
Each Newton iteration eliminates 6×6 blocks from tip to root, solves for
constraint force and incremental rotation, applies Aitken relaxation and
reconstructs the centerline from the material frames. It includes Darboux
bend and twist, geometric stiffness in tension, a positive second-order
curvature correction, Kelvin–Voigt damping and gravity preload for held
styles. The wind coefficient uses `hair.Spec.drag` per second with half
strength along the strand. `hair.SUBSTEPS` and `hair.ITERATIONS` control
the integration budget. `frames[hairrod.ROLLBACKS]` counts rejected strand
substeps. A failed solve carries the old shape along with its moved root.

Moving solids supply contact penalties. The existing volume grid can
supply pressure, friction and local wind. Capsule contacts and triangle
colliders use the existing post-solve projections. Those corrections can
temporarily stretch a segment. Use `hairrod.stepMesh(mut w, mut frames, dt,
collider)` for triangle meshes and short substeps for fast motion.

`./velashot test hairrod` compares cantilever and hanging-chain oscillation
frequencies to the Euler–Bernoulli and Bessel solutions, checks elliptical
section deflection, and compares an L-shaped cantilever to Castigliano's
prediction at two torsional stiffnesses. It also checks held and unheld
strands, wind, root translation, pure axial spin, shutter orientation and
segment length. Frame-by-frame comparisons of contact-heavy grooms against
Bloodshot remain unverified.
