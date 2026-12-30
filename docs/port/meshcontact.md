# Swept contacts with a moving triangle mesh

Use two indexed meshes with the same vertex count and exactly the same corner indices, in metres in world space. The second pose can deform the mesh. The collider is kinematic and two-sided. The solver interpolates each vertex linearly between the supplied poses.

```vela
collider = simcontact.collider(before, after, 0.35, 0.001)
xpbdsolver.stepMesh(mut world, 1.0 / 60.0, collider)
```

For an AVBD world, use `avbdsolver.stepMesh` with the same arguments. Pass the same mesh twice for a stationary obstacle. For several obstacles with the same friction and margin, join them in matching order in both poses. The last two collider arguments are friction and extra clearance in metres. The clearance adds to particle radius.

## What the solver does

The swept bounding volume hierarchy encloses both poses. Each substep queries the corresponding interval of the motion. The contact stage runs after internal constraints and before velocity recovery in both solvers.

- A particle can meet a moving triangle. Further sweeps from the original substep start allow a slide along one surface to encounter another.
- A cloth edge or rod segment can cross a collider edge between frames even when both endpoints miss the obstacle. A collider vertex can also penetrate a large cloth triangle without crossing any of its edges.
- Each feature test advances conservatively using relative endpoint speeds and the projected separation of the two convex features. Contact friction acts on slip relative to the moving surface after impact.
- At an edge or face contact the solver distributes the correction among movable corners using barycentric weights and inverse masses. The denominator is the sum of squared weights times inverse masses. Pinned particles remain fixed. AVBD restarts BDF2 history for corrected particles.
- The solver revisits nearby features after a correction, then checks the endpoints again. `xpbd.SOLID_CONTACTS` counts applied projections, including repeat corrections.

## Bounds and diagnostics

`simcontact.project` returns the first impact time in the substep and the corrected endpoint after resolving additional contacts. A time above 1 means no contact. A closing pinch between opposing planes can make the requested diameter impossible. The point response splits the remaining overlap and sets `limited`. A point sweep also reports `limited` if it reaches its iteration bound.

This is a bounded projection solver. One feature sweep takes up to 192 advances, a moving point takes up to 12 sweeps and the coupled solver takes up to eight passes. Highly constrained folds and opposing obstacles can retain penetration. Smaller time steps help when motion curves significantly between poses. The mesh remains prescribed, receives no reaction forces, and has no closed-volume sign test. These contacts do not implement persistent AVBD mesh multipliers or a general untangling pass.

Run `./velashot test simcontact simcontactfeatures` for moving and deforming surfaces, friction, simultaneous contacts, closing jaws, near misses, parallel edges, mass sharing, pins and BDF2 recovery.
