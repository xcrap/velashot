# tests-sim

What the test files of Bloodshot's `src/sim`, `src/character`, `src/geometry`, `src/core` and `src/scene` prove, case by case, and where Vela proves the same. Also the checks of bad input in those folders. `src/host`, `src/project`, `src/verify` and `tools` are in `tests-host.md`.

## Totals

| Folder | Files | Covered before | Added now | Not possible here |
| --- | --- | --- | --- | --- |
| src/character | 16 | 94 | 1 | 0 |
| src/core | 4 | 24 | 2 | 2 |
| src/geometry | 11 | 55 | 5 | 2 |
| src/scene | 2 | 9 | 3 | 3 |
| src/sim | 51 | 330 | 15 | 1 |
| **All** | **84** | **512** | **26** | **8** |

"Added now" means that at least one part of the case was missing. The words after "Added" say which.

**How it was checked.** A script looked up the numbers of every case in our tests. Then the assertions of each case were read beside those of ours. Expected numbers come from Bloodshot's tests. The function names come from the script and were corrected by hand where it pointed at the wrong one.

**Allocations.** Some cases also count heap allocations. Vela has no such counter, so only their other assertions are covered. Cases that count nothing else are in the last column.

## Finds

No case of a solver failed, and no tolerance was loosened. The finds are bad input that passed without an error. The films are bit-identical.

| Input | What happened | Now |
| --- | --- | --- |
| A mesh with a point, normal or UV that is NaN or infinite | The picture had a hole: 6 of 1536 pixels in a probe | `worldwide` and `world` refuse it |
| A transform with a NaN | The whole object was gone | `worldwide` refuses it |
| A map with a NaN or infinite pixel | A dark spot: 16 of 1536 pixels | `material.addMap` refuses it |
| A map with too few pixels for its size | It stopped with "array index out of bounds at texture.vel:481" | `material.addMap` names the fault |
| A shard whose hull has a point that is not finite, or a bad index | Faces were missing | `fracturespall` refuses it |
| A box of hair with endless walls, or a bevel with the underside outside | Accepted | `worldgroom` refuses it |
| More than 238,609,294 pieces of hair | Accepted | `worldgroom.guide` refuses it, like upstream |
| A light with a place, size or direction that is not finite, or a dome with such a strength or rotation | Accepted. The effect on a picture was not measured | `light` and `lightdome` refuse it |

## Error texts

The 960 error texts of these folders were compared with ours: 377 in character, 284 in sim, 218 in geometry, 46 in scene and 35 in core. A script paired them by their words, and pairs that matched badly were read with the condition around them. Most say the same in other words. The missing ones are the finds above. Two kinds have no counterpart:

- Errors that cannot happen here, such as arrays of a skin with different lengths. Our layout holds them in one array.
- The warnings of `scene/budget.blood` about the limits of a Metal pass.

## Tests inside other files

These folders have 330 more cases in 113 files that are not test files. They were compared by their numbers only, except for the 39 cases with the fewest matches, which were read. One of those was missing, the colour of a lamp against the Planckian curve at eight temperatures (`scene/photography.blood`). It is now in `light`: colors.

## src/character


### character/eval/benchmark_tests.blood (5)

| Case | Here |
| --- | --- |
| side swaps do not improve the score | `solvebench`: sides |
| mismatched clocks fail | `solvebench`: clocks |
| rejects float clocks, out-of-range frames, and empty pictures | `solvebench`: clocks |
| replays frozen dance baseline | `solvebench`: frozen |
| support metrics score labelled plants and air locks | `solvebench`: plants |

### character/eval/godot_check_tests.blood (11)

| Case | Here |
| --- | --- |
| clean case passes | `skincheck`: mutations |
| mirrored import fails world | `skincheck`: mutations |
| resampled clock fails clock | `skincheck`: mutations |
| vertical root fails travel | `skincheck`: mutations |
| plant drift fails support | `skincheck`: mutations |
| advance drift fails clock | `skincheck`: mutations |
| contact flag mismatch fails support | `skincheck`: mutations |
| wrong rest offset fails skeleton | `skincheck`: mutations |
| frozen pose fails world | `skincheck`: mutations |
| observed offsets are supported | `skincheck`: mutations |
| target offsets take priority | `skincheck`: mutations |

### character/eval/parity_tests.blood (8)

| Case | Here |
| --- | --- |
| signal filters and fits | `rigsignal`: golden, filters, temporal |
| tps rbf | `skinfit`: splines |
| retarget tall shape and transfer | `solveretarget`: walkOn, shapes |
| dynamics analysis | `locomotionforce`: golden |
| locomotion swing and stabilize | `locomotion`: golden |
| ground plant | `solveground`: golden |
| solve light over source take | `solve`: golden, main |
| bvh roundtrip | `skinbvh`: roundTrip |

### character/mesh/bvh_tests.blood (3)

| Case | Here |
| --- | --- |
| hierarchy parse, forward kinematics, grounded scale and landmark capture | `skinbvh`: captures |
| window counts and rejected arguments | `skinbvh`: windows |
| motion export round-trips through parse and forward kinematics | `skinbvh`: roundTrip |

### character/mesh/kite_tests.blood (3)

| Case | Here |
| --- | --- |
| palette linear light | `skinbody`: palette |
| primitives, spine blend, and shading | `skinbody`: primitives |
| body runs, validity, normals, colours, symmetry, and bounds | `skinbody`: body |

### character/mesh/mannequin_tests.blood (4)

| Case | Here |
| --- | --- |
| TPS interpolates pivots, reproduces affine maps, and matches scipy | `skinfit`: splines |
| rebind coalesces weights, lands soles, and keeps palette | `skinfit`: rebinding |
| T-pose, missing bone and finger, and colour guards | `skinfit`: guards. **Added:** a colour that is not finite |
| rigid head translation and shoe pad bending | `skinfit`: rebinding |

### character/mesh/skin_tests.blood (5)

| Case | Here |
| --- | --- |
| golden geometry counts and bounds | `skin`: geometry |
| asset structure and bind | `skin`: mannequin, and `tests/skin.py` |
| animation reproduces every sample | `skin`: mannequin, and `tests/skin.py` |
| cargo is rigid and keeps its own size | `skin`: carries, and `tests/skin.py` |
| export is deterministic, screens bad input, and encodes capture | `skin`: mannequin, screens |

### character/motion/dynamics_tests.blood (6)

| Case | Here |
| --- | --- |
| contract curves, shares, capacity and body scaling | `locomotionforce`: shape |
| shoulder moment, box lift rate and arm angular acceleration | `locomotionforce`: arms |
| load transfers within the grip | `locomotionforce`: arms, grips |
| COM, support margin and imbalance suspect | `locomotionforce`: balance |
| effort saturates and fatigue recovers | `locomotionforce`: tiring |
| bad input is refused | `locomotionforce`: arms |

### character/motion/flight_tests.blood (12)

| Case | Here |
| --- | --- |
| floaty hop gains gravity without touching contacts | `locomotionflight`: floaty |
| a wobbling arc becomes one parabola | `locomotionflight`: wobbling |
| an over-curved arc is lowered toward gravity | `locomotionflight`: curved |
| gravity-matched hop is left alone | `locomotionflight`: matched |
| one planted foot is never flight | `locomotionflight`: holding, wobbling |
| missing and transition support over the floor is not flight | `locomotionflight`: holding |
| a chair or dangling feet are not flight | `locomotionflight`: holding, wobbling |
| cropped or occluded air has no landing evidence | `locomotionflight`: holding |
| other body support patches hold the arc down | `locomotionflight`: holding |
| validation names the broken input | `locomotionflight`: validation |
| lost foot in middle of plausible jump blocks correction | `locomotionflight`: unseen |
| turn on one toe does not trigger a jump | `locomotionflight`: holding |

### character/motion/rapid_tests.blood (2)

| Case | Here |
| --- | --- |
| crossing is not a swap but a short label inversion is repaired | `locomotionrapid`: cleaning |
| bridge, short plants, roll, and settle smoke | `locomotionrapid`: pushing, plants |

### character/rig/style_tests.blood (4)

| Case | Here |
| --- | --- |
| defaults and presets validate the grasp envelope | `rigstyle`: styles |
| ease is flat at both boundaries and monotone | `rigstyle`: styles |
| direct retimes a v1 score and rejects invalid channels and beats | `rigstyle`: retimes |
| kinematics keeps the foot-path endpoints and contact invariants | `rigstyle`: moves |

### character/rig/viseme_tests.blood (7)

| Case | Here |
| --- | --- |
| empty input yields Rest track or empty on zero duration | `rigspeech`: tracks |
| digraphs, silent e, and consonant classes | `rigspeech`: spelling |
| bilabial dominance holds even on 1-frame words | `rigspeech`: tracks |
| globin intro alignment, pauses, bilabials, and blinks | `rigspeech`: globin |
| english exceptions and alveolar l/r mappings | `rigspeech`: spelling |
| to you glides through Ee into Ooh instead of freezing | `rigspeech`: timing |
| anticipation lead shifts cue earlier | `rigspeech`: timing |

### character/solve/direct_tests.blood (10)

| Case | Here |
| --- | --- |
| fit objective analytic gradient matches finite differences | `solvefit`: slopes |
| scipy golden ungrounded and grounded on synthetic film | `solvedirect`: goldens |
| motion is from source not action template | `solvedirect`: sourced |
| refuses long occlusion and invalid option combinations | `solvedirect`: refusals |
| explicit identity swap edit restores clean reconstruction | `solvedirect`: steady, edited |
| steady suppresses depth flicker and head follows yaw turn | `solvedirect`: steady |
| json take decode and report serialization round-trip | `solvejson`: roundTrip |
| actor has one symmetric shape and exports target rig | `solvedirect`: actor |
| refined spine shares twist and preserves rigid links | `solvedirect`: refined |
| precomputed depth_prior populates report and rejects bad length | `solvejson`: main; `solvedirect`: refusals |

### character/solve/ground_tests.blood (7)

| Case | Here |
| --- | --- |
| height objective analytic gradient matches finite differences | `solveground`: slopes |
| floor_height and articulated_floor match boot sole geometry | `solveground`: floors, kneeling |
| depth solve cancels locked ankle drift and handles 1 frame | `solveground`: depths, floors |
| detect finds jump flight, rejects missing feet and high foot | `solveground`: contacts |
| sole_directions and foot_angles point then level a raised foot | `solveground`: pointing |
| staggered takeoff does not snap a straight knee | `solveground`: staggered |
| plant calibrated mode and unreachable anchor rejection | `solveground`: calibrated |

### character/solve/retarget_tests.blood (4)

| Case | Here |
| --- | --- |
| perf ret shape validates profiles and preserves rest geometry | `solveretarget`: shapes |
| perf ret transfer recruits socket for a held palm | `solveretarget`: socket |
| perf ret transfer leans into a palm without moving either shoe | `solveretarget`: leaning |
| perf ret rebind scales segments, blends weights, and moves fingers | `skin`: retargeted |

### character/solve/supports_tests.blood (4)

| Case | Here |
| --- | --- |
| toe and heel pivots do not lock the whole shoe | `solvefloor`: soles |
| knee pad keeps exact shin length | `solvefloor`: knees |
| palm support holds wrist without stretching the arm | `solvefloor`: arms |
| detect, brace, report, and clear_knee geometry | `solvefloor`: picture |

## src/core


### core/anim/spatial_tests.blood (13)

| Case | Here |
| --- | --- |
| a curved 8K path advances by exact arc distance and reports tangent velocity | `motionpath`: arches |
| point replacement, a collapsed segment, a hold and repeated positions with a loop | `motionpath`: policies |
| auto and continuous spatial handles join along the tangent and share temporal speed | `motionpath`: joins |
| an extreme spatial speed shortens influence; invalid components and handles stay finite | `motionpath`: extremes |
| independent temporal and spatial Beziers agree with a central difference through a tight S | `motionpath`: differences |
| 1000-key arbitrary-time scalar and curved point scrubbing allocates nothing | `motionpath`: crowded. Allocations are not counted. **Added:** all of it |
| roving two unequal cubic arches and a line uses travelled distance, not chord lengths | `motionpath`: roving |
| independent roving runs keep pins, an intervening hold, and easing outside the runs | `motionpath`: runs, policies |
| roving zero-length spans reserve one ns; loops with coincident ends still travel | `motionpath`: roving |
| cumulative ns rounding keeps keys distinct and velocity uses the actual solved span | `motionpath`: roving |
| reject unbounded, stationary, held or unrepresentable roving runs as timeline errors | `motionpath`: main |
| all pins keep the ordinary empty, sort and duplicate policies | `motionpath`: pins. **Added:** all of it |
| core ease, time, color, and PointTrack sampling allocate 0 heap bytes | Not possible here: it only counts heap allocations. `clock`, `color` and `motionpath` test the values |

### core/bounds_tests.blood (3)

| Case | Here |
| --- | --- |
| empty, inverted, degenerate, and non-finite inputs collapse cleanly | `motionbounds`: collapses |
| from_points, union, intersect, expand, contains, and volume_m3 | `motionbounds`: sets |
| Codec round-trip and invalid payload rejection | `motionbounds`: stored |

### core/field_tests.blood (6)

| Case | Here |
| --- | --- |
| const, unsorted keys, clamping, easing, empty, and hash | `motionfield`: curves |
| axes, time, exact SDFs, combinators, warp, custom, and hash | `motionfield`: shapes |
| fbm modes, determinism, and seamless loop_period | `motionfield`: noises |
| from_events growth, decay, energy scaling, and modes | `motionfield`: marks |
| primitives, divergence-free curl, wind, and VecGrid trilinear | `motionfield`: flows, grids |
| const, rgb, ramp, mix, and hash | `motionfield`: colors |

### core/take_tests.blood (6)

| Case | Here |
| --- | --- |
| round-trip primitives, vectors, tuples, options, and reject corruption | Not possible here: single values have no codec here. `project` and the takes store whole words, and `seqtake`: cache, damage refuse spoiled files |
| hex round-trip, invalid hex rejection, and hasher domain separation | `seqhash`: domains |
| monoid laws, deterministic sort, filter, in_range, capped, and codec | `seqevent`: main |
| unwrapped shutter continuity across looped, reversed, scaled, clamped, compose | `motiontime`: maps |
| cache hit on Look edit, miss on Sim/seed/dt/version, no poison, corrupt recovery | `seqtake`: cache |
| coupled, split, map, hook, resumable, preroll/tail, remap, looped, and replay | `seqtake`: views |

## src/geometry


### geometry/io/glb_export_tests.blood (9)

| Case | Here |
| --- | --- |
| round-trip meshes, materials, transforms, RGBA8 albedo and slope16 | `meshio`: testScene |
| empty scene and invalid geometry or stream bounds | `meshio`: testBadScenes, testPictures, testScene |
| cached normal_image16 rejected as albedo_map | `meshio`: testScene |
| reject instanced groom guide tape while allowing unreferenced groom | `meshio`: testScene, testNumbers |
| preserves instance names, escapes JSON, and keeps part_N fallback | `meshio`: testNames, testScene |
| clear transmissive thin slab round-trips thin_thickness without attenuationDistance | `meshio`: testScene, testNumbers, testThin |
| Paint3D vertex colors export as linear COLOR_0 and round-trip | `meshio`: testPaint |
| unpainted stays unchanged alongside painted, shared, and shutter-painted meshes | `meshio`: testScene, testNumbers |
| rejects truncated paint spans and invalid vertex colors | `meshio`: testPaint, testScene |

### geometry/io/print_export_tests.blood (4)

| Case | Here |
| --- | --- |
| unit cube 1 m -> 1000 mm Z-up seated manifold audit | `meshio`: testAudit |
| defect detection, overhang, welding, and invalid inputs | `meshio`: testDefects, testFlips |
| binary STL encode/decode round-trip and validation | `meshio`: testStl, testNumbers |
| OBJ and 3MF deterministic output and archive integrity | `meshio`: testDefects |

### geometry/mesh/decimate_tests.blood (6)

| Case | Here |
| --- | --- |
| dense icosphere 5120 -> 500 stays closed, outward CCW, accurate, and deterministic | `meshops`: testDecimated |
| open subdivided grid preserves outer rectangle with preserve_border | `meshops`: testDecimated |
| sharp-creased subdivided cube keeps all 8 corners and 90-deg faces | `meshops`: testDecimated |
| UV-seam torus preserves UV bounds and does not bleed across seam | `meshops`: testDecimated |
| no-op, empty, invalid, degenerate, max_error, and target_tris == 0 | `meshops`: testDecimated |
| optional part_ids preserves part boundaries and keeps default bit-identical | `meshops`: testDecimated |

### geometry/mesh/geometry_guards_tests.blood (6)

| Case | Here |
| --- | --- |
| shutter_mesh rejects non-finite endpoint positions and normals without mutating bank | `worldwide`: badMeshes. **Added:** all of it |
| glbe_append_orm_png preserves mr-only texture dimensions | `meshio`: testPacked |
| Transform3D.quaternion returns identity for zero, subnormal, non-finite, and overflowing inputs | `mesh`: testTransforms |
| prepared ops preserve degenerate cylinder, capsule, and non-unit axis distances | `sdf`: programs. **Added:** the capsule, torus and plane |
| wrapped bilinear handles tiny negative UVs and 1xN / Nx1 heightmaps | `meshops`: testThinMaps, testDecimated |
| MSL guards for ink_trail, distortion_wave, and blood_rain stay present | Not possible here: it searches the text of three Metal shaders. `stamp*` has them in Vela, with their own tests |

### geometry/mesh/mesh3d_build_tests.blood (5)

| Case | Here |
| --- | --- |
| slab_segs triangle counts and slab_arclen parity | `mesh`: testSlab |
| quads and axis-aligned, oriented, reflected, and beveled boxes | `mesh`: testBoxes, testLathe |
| cylinder, tube, cone, strut, and continuous sagging cable | `mesh`: testTubes |
| push_mesh (incl. mirrored non-uniform scale) and disc | `meshops`: testParts, testPins |
| hex_nut, arc_shell, perforated_plate, and lathe_scalloped | `meshops`: testParts |

### geometry/mesh/mesh3d_hardsurface_tests.blood (6)

| Case | Here |
| --- | --- |
| welded merges coincident verts, drops degenerates, and is deterministic | `meshops`: testWelded |
| creased_normals keeps cube sharp and cylinder barrel smooth | `meshops`: testCreased |
| solidified produces watertight shells for offsets -1, 0, +1 | `meshops`: testSolidified |
| extrude_polygon with L-shape, 1 hole, 2 holes, and bevel | `meshops`: testExtruded |
| beveled cube and concave L-bracket are watertight for segs 1..=3 | `meshops`: testBeveled, testParts |
| QuadMesh Catmull-Clark smooth, semi-sharp, and hard creases | `meshops`: testCages, testParts |

### geometry/mesh/mesh3d_tests.blood (10)

| Case | Here |
| --- | --- |
| rejecting a short shutter endpoint leaves the previous mesh intact | `worldwide`: badMeshes. **Added:** all of it |
| cyclorama_arclen preserves geometry and linear u with uniform dv/ds | `mesh`: testSweep |
| cyclorama_arclen stays finite on zero-radius, zero-length, and non-finite inputs | `mesh`: testArclen |
| slab_arclen preserves geometry with uniform arc-length UVs and symmetry | `mesh`: testSlab |
| slab_arclen matches slab at zero radius and stays continuous to sphere | `mesh`: testSlab |
| slab_arclen stays finite on degenerate, non-finite, and huge extents | `mesh`: testSlabLimits. **Added:** all of it |
| Geometry3D.add rejects invalid meshes and leaves bank intact | `worldwide`: badMeshes; `world`: testBadPoints. **Added:** all of it |
| Mesh3D.lathe_profile splits creases, keeps arcs smooth, and maps arc-length V | `mesh`: testProfile, testSlab |
| Mesh3D structurally implements std.Clone with independent buffers | Not possible here: a mesh is an array, and Vela copies or moves arrays itself |
| sphere, octahedron and icosphere counts, winding, normals and UVs | `mesh`: testRound |

### geometry/mesh/spline3d_tests.blood (4)

| Case | Here |
| --- | --- |
| centripetal and closed splines interpolate every control point | `spline`: testSplines |
| sample_arclen spacing uniformity is well under 1 percent | `spline`: testEven |
| smooth_curve_gaussian reduces jitter and preserves constants | `spline`: testSplines |
| rounded rect loop and wrap arch have exact extents and spacing | `spline`: testPaths |

### geometry/sdf/sdf3d_tests.blood (5)

| Case | Here |
| --- | --- |
| unit sphere is closed outward 2-manifold with accurate volume and normals | `sdf`: denseMeshes, programs, normals |
| smooth union bridges two spheres cleanly and increases volume | `sdf`: denseMeshes |
| primitives, modifiers, and box minus sphere cavity match exact math | `sdf`: programs, denseMeshes |
| sdf_mesh_samples matches sdf_mesh topology and volume | `sdf`: denseMeshes, programs |
| deterministic output and validation errors | `sdf`: rejects |

### geometry/svg/svg_external_tests.blood (1)

| Case | Here |
| --- | --- |
| external namespace constructs SvgLimits and SVG literals | `svg`: external, groups |

### geometry/svg/svg_tests.blood (6)

| Case | Here |
| --- | --- |
| equation-scale document exceeds 64 paths and 256 commands per path | `svg`: equations |
| nested group transforms, negative scale, and inherited paint | `svg`: groups, commands |
| all path commands M/L/H/V/C/S/Q/T/A/Z and basic shapes | `svg`: commands |
| compound glyph holes, nonzero vs evenodd, and nested islands | `svg`: holes, equations, commands |
| deterministic flattening and flat/extruded Mesh3D conversion | `svg`: meshes, equations |
| fails closed on limits, NaN/Inf, malformed XML, entities, and deep nesting | `svg`: failures |

## src/scene


### scene/assembly/shot_tests.blood (9)

| Case | Here |
| --- | --- |
| mm and deg convert SI units | `scenerig`: units, pictures |
| all 9 Light variants, resolved Finish, Emit, and moving_instance match Scene3D words | `scenerig`: lampsAgree, moments |
| stale PartId, stale Seat, duplicate name, and identical-path rebinding | `scenerig`: names |
| validation rejects invalid exposures before mutating Scene3D | `scenerig`: moments |
| MirrorZ reflects in parent frame with det > 0 and refuses nested MirrorZ | `scenerig`: mirrors, images, names |
| two-joint arm shutter composes chains and refuses >90 deg rotation | `scenerig`: joints, turns |
| 10,000-copy scatter shares one mesh, empty scatter emits none, and two rigs share one bank | `scenerig`: scattered |
| second expose reuses Scene3D.scratch with zero heap allocations | `scenerig`: scattered draws the same rigs twice. Allocations are not counted |
| invalid mesh, map-slot conflict, and NoChart are named faults | `scenerig`: names |

### scene/scene3d_abi_tests.blood (6)

| Case | Here |
| --- | --- |
| camera (80-float), plume, and burst jet packets match 104-float draw layout | Not possible here: it packs floats for Metal, and the World replaces the record (docs/port/tracer.md) |
| opacity and holdout preserve map wrap, normal flip and scatter | Not possible here: it packs floats for Metal, and the World replaces the record (docs/port/tracer.md). Each flag has its own word in `material` |
| thin-wall slab conserves energy when sigma_a is zero | `sceneslab`: main. **Added:** all of it |
| plume packet packs typed solver/render fields into slots 80..87 with zero default | `pyro`: sources. **Added:** the dust and the ground colour |
| coupled plume flags and shutter poses preserve the 104-float draw stride | `pyro`: sources. **Added:** the solver flags |
| cast_shadow and transparent_shadows pack without changing stride | Not possible here: it packs floats for Metal, and the World replaces the record (docs/port/tracer.md). `tracelamp` and `tracephoton` test lights without shadows, `tracesolid` tests transparent shadows |

## src/sim


### sim/avbd/avbd_external_tests.blood (1)

| Case | Here |
| --- | --- |
| external namespace constructs AvbdConfig and AvbdClothSpec literals | `avbd`: settings. **Added:** all of it |

### sim/avbd/avbd_tests.blood (13)

| Case | Here |
| --- | --- |
| zero-gravity rigid translation and rotation invariance | `avbd`: rigid |
| orthotropic warp vs weft vs 45-deg bias, shear locking, and degenerate UV fallback | `avbd`: threads |
| 2HB bending hysteresis retains crease vs elastic recovery | `avbd`: folds |
| 20-deg incline sticks velvet and slides silk / steeper slope | `avbdsolver`: slopes |
| 32x32 velvet stepped-box drop settles cleanly with 0 warm allocs | `avbddrape`: drape. Allocations are not counted |
| 32x32 weighted-hem velvet on sphere + floor holds crown without floor glue | `avbddrape`: drape |
| scaled offset-crown velvet drape holds low 2-to-4s max vertex drift | `avbdsolver`: crown |
| thin 2-layer stack stays separated with OGC self-contact and 0 warm allocs | `avbdself`: stack |
| 2-run replay and checkpoint/resume are 100% bit-identical | `avbdcodec`: scene |
| rigid-mode deformation damping preserves translation and spin | `avbd`: rigid |
| flat-floor 2HB hemmed velvet settles without dual inflation or sleep | `avbdsolver`: flat |
| 2-layer curved linen and silk on sphere stays crossing-free | `avbdself`: curved |
| isotropic sheets have six-neighbor interiors and uniform mass | `avbd`: even |

### sim/avbd/fall_tests.blood (7)

| Case | Here |
| --- | --- |
| a sheet in vacuum accelerates at one g | `avbd`: vacuum, rigid |
| broadside drag matches chiffon and denim terminal speeds | `avbd`: terminal, folds |
| a tilted sheet glides towards the low edge with no work from lift | `avbd`: glide |
| deformation damping is independent, explicit and checkpointed | `avbdcodec`: handedOver; `avbd`: calming. **Added:** damping through a checkpoint |
| a supported crown leaves the distant skirt in free fall | `avbdsolver`: skirt |
| dry bending dissipates a folded mode and preserves momentum | `avbd`: dry, rigid |
| a slow arrival cannot rewind to the gap before contact | `avbdsolver`: arrival |

### sim/avbd/layered_tests.blood (4)

| Case | Here |
| --- | --- |
| coupled 2-layer thin stack settles with 0 crossings, 0 warm allocs, and bit-exact resume | `avbdself`: coupled. **Added:** a loaded stack goes on bit for bit |
| live checkpoint resume matches mid-impact active OGC duals bit-for-bit | `avbdcodec`: meeting |
| coupled island does not glue a sliding upper cloth on an incline | `avbdself`: sliding |
| ultra-light thin chiffon on 90mm sphere settles without skirt chatter | `avbdsolver`: chiffon |

### sim/collider_tests.blood (2)

| Case | Here |
| --- | --- |
| exact SDF, normals, rotated shapes, time-varying Sdf, and hash | `rigidshape`: testDistances |
| adapter parity across rigid, XPBD, MPM, and liquid | `liquidshape`: same, main |

### sim/deform/deform_tests.blood (10)

| Case | Here |
| --- | --- |
| zero impulse is exact identity | `deform`: testIdentity |
| below-yield recovers, above-yield persists and strain-hardens | `deform`: testYield |
| axial hood compression produces perpendicular upward buckling | `deform`: testHood |
| shared-cage 0.30 m roof crush keeps zero inner-headliner poke-through | `deform`: testLining |
| sand transfers dirt and asphalt high-slip transfers bare-metal scrape | `deform`: testSurfaces |
| split_creases delegates to Mesh3D.creased_normals and keeps 1:1 damage | `deform`: testSplit |
| bake_damage_mask, keyframes, and determinism | `deform`: testMask |
| apply_contacts holds pristine shape until impact and crushes on contact | `deform`: testContacts |
| sample_point matches deform_mesh and max_buckle clamps upward tenting | `deform`: testPoint |
| sharp crease folds are bounded, strain-scaled, deterministic, and peak VertexDamage | `deform`: testRidges |

### sim/drape3d_tests.blood (7)

| Case | Here |
| --- | --- |
| the same load stretches the soft weft but barely extends the warp | `deformdrape`: testStretch |
| a transverse pull changes the yarn crossing angle without lengthening the warp | `deformdrape`: testShear |
| elastic bending releases a right-angle crease and yielding takes a set | `deformdrape`: testCrease |
| seven percent extra cut length forms repeatable folds above a backboard | `deformdrape`: testFolds |
| a split UV cuff solves exactly as one loop with directed body clearances | `deformdrape`: testCuff |
| the barrel and round cap stop a sheet under load | `deformdrape`: testBarrel |
| incompatible attachments fail without publishing a partial mesh | `deformdrape`: testFaults |

### sim/fluid/surface_aniso_tests.blood (10)

| Case | Here |
| --- | --- |
| flat 20x20 sheet at (100,-50,200) at mm and m scales | `fluidsurface`: sheets |
| thin curved ribbon stays connected under Anisotropic | `fluidsurface`: ribbon |
| isolated droplet routes to droplets and SphereCloud3D with 0 tris | `fluidsurface`: lonely |
| ZhuBridson draft mode is closed, outward-CCW, and sparse | `fluidsurface`: drafts |
| Taubin smoothing preserves volume over 10 iterations | `fluidsurface`: smoothing |
| meniscus lifts hydrophilic rim, depresses mercury, leaves interior flat | `fluidsurface`: menisci |
| Jacobi 3x3 handles isotropic, planar, collinear, and zero matrices | `fluidsurface`: matrices |
| serial repeat and surface_liquid_par are bit-identical | `fluidsurface`: repeats, drafts |
| all eight presets have valid SI and optical constants | `fluid`: presets |
| round-trip, key mismatch miss, and corrupted-byte rejection | `fluidcache`: main |

### sim/fluid/whitewater_tests.blood (8)

| Case | Here |
| --- | --- |
| calm static pool emits strictly zero whitewater | `fluidwhite`: main |
| impinging splash emits spray, foam, and bubbles and respects cap | `fluidwhite`: splashes |
| bubble rises via buoyancy to foam and spray falls under gravity | `fluidwhite`: rises, clouds |
| cloud exports, foam map, and materials are valid | `fluidwhite`: clouds. **Added:** the material of foam |
| capillary bleed spreads like sqrt(t) and conserves moisture | `fluidwet`: bleeds |
| drying, slope drip, and oriented-quad particle stamping | `fluidwet`: touches, dries |
| bit-identical determinism across two runs | `fluidwhite`: repeats; `fluidwet`: repeats |
| warm step reuses scratch buffers | `fluidwhite`: repeats. Allocations are not counted |

### sim/fracture/cleave3d_tests.blood (1)

| Case | Here |
| --- | --- |
| unit cube mass properties and tagged clip provenance | `fracturecleave`: testTags |

### sim/fracture/glass_craze_tests.blood (5)

| Case | Here |
| --- | --- |
| glass craze progress=0 is completely clean and uncracked | `fracturecraze`: testClean, testWeakHole |
| tempered craze tilts micro-dice facets, frosts cracks and punches hole strictly near impact | `fracturecraze`: testTempered |
| laminated multi-impact spiderweb is deterministic and 1024x1024 bakes cleanly | `fracturecraze`: testLaminated |
| laminated wobble, broken-arc rings, and pulverized impact core | `fracturecraze`: testWobble |
| tempered and hybrid punch hole_radius even at zero or tiny strength | `fracturecraze`: testWeakHole |

### sim/fracture/spall_tests.blood (14)

| Case | Here |
| --- | --- |
| matching halves are exact negatives across axis and oblique cuts | `fracturespall`: testHalves |
| proud aggregate stones match sockets in the opposite half and stay behind skin | `fracturespall`: testStones |
| fracture silhouette edge deviates > 2 mm RMS vs ~0 on plain shard | `fracturespall`: testEdge |
| edge chips are patchy and strictly remove volume | `fracturespall`: testChips |
| watertight, non-degenerate, finite across multiple seeds and subdivided caps | `fracturespall`: testSeeds |
| sparse envelope planner matches dense meshing bit-identically | `fracturespall`: testPlanner |
| flake scars are bounded and creased, and never step | `fracturespall`: testFlakes |
| a break close behind a face never shows through it | `fracturespall`: testSlab |
| the faces of a shard do not depend on where it stands | `fracturespall`: testFar |
| a shard keeps every stone that can touch it, out to the tip of a thin wedge | `fracturespall`: testWedge, testRefusals |
| slivers cut off by relief never hang beside the shard | `fracturespall`: testSlivers, testStones |
| provenance skin, stone, tone stability, cavity, and source-space box UVs | `fracturespall`: testSurface |
| determinism across repeated runs and serial vs parallel spall_all | `fracturespall`: testRepeat |
| degenerate shards and invalid specs are handled cleanly | `fracturespall`: testRefusals. **Added:** a hull that is not finite or has bad indices, and no shards |

### sim/fracture/voronoi_shell_tests.blood (4)

| Case | Here |
| --- | --- |
| curved dome Voronoi preserves area, UVs, thickness and outward normals | `fractureshell`: testDome. **Added:** triangles face outwards and none is flat |
| impact clustering yields smaller shards near impact and radial rings work | `fractureshell`: testImpact |
| Voronoi shell is bit-exact deterministic and handles 2000-tri dome | `fractureshell`: testLarge |
| Voronoi shell edge_jitter subdivides cut edges with valid outward normals | `fractureshell`: testJitter |

### sim/fracture/voronoi_solid_tests.blood (6)

| Case | Here |
| --- | --- |
| 30-shard box is closed, outward-CCW, and conserves volume within 0.1% | `fracture`: testBox |
| 100-shard pillar conserves volume within 0.1% with symmetric adjacency | `fracture`: testPillar |
| cylinder and convex Mesh3D inputs fracture cleanly | `fracture`: testInputs |
| anisotropic scaling produces elongated wood splinters | `fracture`: testSplinters |
| impact-clustered sites produce smaller shards near impact | `fracture`: testImpact |
| FBM-displaced interior caps stay closed and conserve volume | `fracture`: testRough |

### sim/liquid/liquid_tests.blood (10)

| Case | Here |
| --- | --- |
| hydrostatic box pressure, divergence, and volume drift | `liquidsolver`: stillWater |
| APIC preserves > 90% angular momentum vs. PIC | `liquidsolver`: spins |
| zero leak through 2 mm curved HollowCylinder (dx = 5 mm) | `liquidsolid`: leaks |
| plunging sphere pushes liquid and logs upward 2-way impulse | `liquidsolid`: plunge |
| GFM surface tension rounds an elongated zero-g droplet | `liquidtension`: drop |
| Ando-Tsuruno thin-sheet preservation splits and respects cap | `liquidsheet`: stretch, main |
| narrow-band uses strictly fewer particles with accurate surface | `liquidsolver`: bands |
| two identical runs are bit-identical | `liquidsolver`: main |
| warm substep reuses scratch buffers with zero heap allocations | `liquidsolver`: main |
| warm adhesion and implicit tension reuse scratch buffers | `liquidtension`: drop, sessile |

### sim/liquid/pressure_tests.blood (1)

| Case | Here |
| --- | --- |
| MIC0 falls back to Jacobi on zero or non-finite rho_new | `liquidpressure`: main |

### sim/liquid/viscosity_tests.blood (8)

| Case | Here |
| --- | --- |
| zero viscosity is exact no-op and presets populate config | `liquidviscosity`: models, bridge |
| plane Poiseuille flow matches analytic parabola | `liquidviscosity`: plates |
| honey stays stable far past viscous CFL and mounds slowly | `liquidviscosity`: honey |
| Carreau-Yasuda blood and Casson shear-thin analytically and in flow | `liquidviscosity`: models |
| semi-implicit tension stays stable and rounds drop at 12x capillary dt | `liquidtension`: drop |
| hydrophilic drop spreads more than hydrophobic drop | `liquidtension`: sessile, main |
| to_surface_particles feeds surface_liquid, Droplet, and is bit-identical | `liquidviscosity`: bridge |
| warm viscosity solve and g2p drop compaction do zero heap allocs | `liquidviscosity`: models |

### sim/mpm/mpm_tests.blood (7)

| Case | Here |
| --- | --- |
| rotation-variant SVD and polar across edge cases | `mpmsvd`: main |
| higher friction angle yields taller, steeper repose pile | `mpmmatter`: sand |
| snowball compacts, hardens, and does not bounce like rubber | `mpmmatter`: snow |
| fixed-corotated jelly bounces and preserves volume | `mpmmatter`: jelly |
| higher yield stress holds a thicker mound than low-yield mud | `mpmmatter`: slump, main |
| spinning moving cylinder kicks sand upward and outward | `mpmmatter`: wheel |
| SphereCloud3D, surface_liquid bridge, and bit-identical determinism | `mpm`: exports |

### sim/organic/botanical_tests.blood (9)

| Case | Here |
| --- | --- |
| all 5 species presets are bit-identical across runs | `organic`: twice, main |
| spatial-hash Growth3D matches brute force bit-for-bit including ties | `organic`: ties. **Added:** the comparison with a plain search, and ties |
| spatial-hash scales to 5000 attractors with connected finite DAG | `organic`: crowded |
| pipe-model law, monotone taper, and root flare hold across exponents | `organicbark`: pipes |
| Bishop-frame bark tubes are outward-CCW, twist-free, metre-UV, and LOD-scaled | `organicbark`: bend |
| phyllotaxis angles, cambered leaf area, and all 5 leaf shapes | `organicleaf`: shapes, angles |
| 5 species have distinct silhouettes and willow tips droop | `organic`: silhouettes |
| progressive scorch and canopy shedding are monotonic with heat | `organicleaf`: fire |
| hierarchical wind sway anchors root, bends crown, loops exactly, and exports shutter poses | `organicwind`: main |

### sim/particles/billow_tests.blood (10)

| Case | Here |
| --- | --- |
| bounds, zero border, zero outside reach, and degenerate inputs | `particlebillow`: bounds |
| rolling and moving a lone puff is a rigid transform | `particlebillow`: rigid |
| fresh rim is crisper and heavier than aged rim | `particlebillow`: aging |
| overlapping puffs preserve creases and clamp to 1 | `particlebillow`: creases |
| medium stores what Geometry3D.volume would and recovers the albedo | `particlebillow`: media. **Added:** all of it |
| 1 worker and PoolTasks produce bit-identical output | `particlebillow`: workers |
| more overlap than memory holds is an error, not a wrong cloud | `particlebillow`: crowds. **Added:** all of it |
| Turner closed form, momentum conservation, continuity, and floor | `particlebillow`: jets |
| birth_s smooth C1 ramp prevents launch pop-in | `particlebillow`: births |
| floor_y squash, lateral spread, smooth taper, and bit-identical default | `particlebillow`: floors |

### sim/particles/debris3d_tests.blood (7)

| Case | Here |
| --- | --- |
| 10k DebrisCloud3D keeps fixed topology, power-law sizes and determinism | `particledebris`: many |
| debris bounces and settles on ground, heightfield and OBB deflector | `particledebris`: grounds |
| SparkStreak aligns with velocity, min_angular_rad, chunking and DynamicMesh3D | `particledebris`: sparks |
| MetalScrap emits bent, thick, flat-creased fixed-topology shards | `particledebris`: scraps |
| exclude_boxes suppresses particles and spark streaks inside a cabin | `particledebris`: cabins |
| bake_shutter open and close match bake_pose on 0-anchored step_s grid | `particledebris`: offGrid, grounds |
| DebrisCloud3D checkpoints are 0-bit identical across sequential, reverse, cold-seek and t=0 | `particledebris`: keeps |

### sim/particles/emitter_tests.blood (4)

| Case | Here |
| --- | --- |
| monoid laws and order-independent determinism | `particleemit`: merging |
| looped exact seam continuity and overlapping cycles | `particleemit`: looping |
| forces (gravity, drag, wind, buoyancy, floor Plane, Collide) | `particleemit`: forces |
| trail and from_events -> billows -> Volume.bake -> Scene3D.volume | `particleemit`: trails |

### sim/particles/particles_tests.blood (12)

| Case | Here |
| --- | --- |
| burst at zero, streaming after one period, exact half-open deaths | `particle`: births |
| zero rate, delayed one-nanosecond burst and disabled lifetimes | `particle`: births |
| 120 Hz births follow exact frame floors; steady counts include fractional frame clocks | `particle`: frames |
| moving source freezes at each birth, then velocity and gravity act in world space | `particle`: paths |
| analytic drag includes gravity, terminal speed and the weak-drag limit | `particle`: paths |
| life curves use independent knots and premultiply linear color after interpolation | `particle`: looks |
| line, box, shell and volume supports; the volume is uniform in r cubed | `particle`: shapes |
| spread covers a solid-angle cone about a pole with bounded speed variation | `particle`: shapes |
| seeking, playback, split ranges and reverse single-index reads agree bit for bit | `particle`: seeking |
| packed Metal stride, empty ranges and atomic capacity failure | `particle`: seeking |
| max timestamp stays exact; invalid and huge parameters cannot produce non-finite instances | `particle`: extremes |
| ParticleSystem sampling allocates 0 heap bytes | Not possible here: it only counts heap allocations. `particle` tests the values |

### sim/particles/volume_tests.blood (7)

| Case | Here |
| --- | --- |
| defaults, derived majorant, phase variants, and emission | `materialvolume`: media |
| monoid laws, empty-bounds law, clipping, and with_medium | `particlevolume`: lists |
| VoxelBudget Coarsen, Fail, and Tile (plus rewind on error) | `particlevolume`: budgets |
| billows bake and Scene3D.volume match manual bake_billows + hull + ior 1.0 | `particlevolume`: parity |
| Volume.field and Volume.masked bake, time, tiling, and zero-mask culling | `particlevolume`: fields |
| VoxelBudget.world_locked snaps bounds and tiles to integer multiples of min_cell_m | `particlevolume`: locks |
| DustSim.source_track and DustSim.bake lower cleanly to Scene3D.volume | `pyrodust`: tracked |

### sim/pyro/dbm_arc_mesh_tests.blood (2)

| Case | Here |
| --- | --- |
| non-positive clearance keeps tube radius strictly positive | `pyroarc`: tight |
| sample_lights returns empty when no segment is revealed | `pyroarc`: hidden. **Added:** all of it |

### sim/pyro/dbm_arc_tests.blood (6)

| Case | Here |
| --- | --- |
| all 4 presets are bit-identical across replays and connect continuously | `pyroarc`: presets |
| higher eta produces fewer side branches and a straighter main channel | `pyroarc`: exponents |
| insulating sphere and box obstacles are never penetrated | `pyroarc`: insulators |
| temporal envelope and ArcLightSample conserve stroke power within 1% | `pyroarc`: strike |
| Bishop-frame core and corona Mesh3D have zero NaNs and outward normals | `pyroarc`: meshes |
| subdivisions share the leader step and taper to fine, dim tips | `pyroarc`: kinks |

### sim/pyro/dust_tests.blood (5)

| Case | Here |
| --- | --- |
| continuous 15 m/s swept emission has zero gaps, zero pops, and smooth mass | `pyrodust`: ribbon |
| cold heavy dust settles downward and rolls outward along floor y=0 | `pyrodust`: floor |
| moving sphere punches forward velocity and nonzero vortex wake | `pyrodust`: wake |
| world-locked export, wavelet up-res, smooth events, and determinism | `pyrodust`: main |
| warm step reuses scratch buffers with zero heap allocations | `pyrodust`: kinds |

### sim/pyro/frost_ice_tests.blood (5)

| Case | Here |
| --- | --- |
| frost is empty at 0, strictly monotonic in progress, and deterministic | `pyrofrost`: progress |
| single centered crystal exhibits non-trivial 6-fold dendritic symmetry | `pyrofrost`: sixfold |
| periodic frost wraps edges seamlessly | `pyrofrost`: seam |
| internal ice veils and bubbles stay strictly inside margin with dense core | `pyrofrost`: ice |
| curved plumes leave translucent rime and repeat across the seam | `pyrofrost`: repeats |

### sim/rigid/ccd_tests.blood (19)

| Case | Here |
| --- | --- |
| CCD tail-slide stores projected velocity in RigidWorld.step | `rigidccd`: testChute |
| CCD tail-slide stores projected velocity in ccd_integrate_body | `rigidccd`: testChute |
| CCD stops elongated OBB from tunneling through finite OBB wall | `rigidccd`: testBars |
| CCD lets near-miss elongated OBB clear finite OBB wall | `rigidccd`: testBars |
| CCD stops rotated elongated OBB against rotated finite wall | `rigidccd`: testBars |
| CCD catches perpendicular edge-edge thin-rod crossing | `rigidccd`: testBars |
| CCD stops elongated OBB against static sphere | `rigidccd`: testBars |
| CCD stops vertical rod cleanly on static plane | `rigidccd`: testLanding |
| CCD stops 45-degree tilted rod at lowest corner on static plane | `rigidccd`: testBars, testLanding |
| CCD stops vertical capsule and convex hull cleanly on static plane | `rigidccd`: testLanding |
| CCD slides chip, box, and cube across flush 2 m tiles like a single slab | `rigidccd`: testTiles |
| CCD slides fast sphere across flush 2 m tiles without launching | `rigidccd`: testTiles |
| CCD slides convex hull across flush 2 m tiles like a single slab | `rigidccd`: testTiles |
| CCD slides diagonally across 4-way flush tile corners | `rigidccd`: testTiles |
| CCD slides across tilted 20-degree flush coplanar ramp tiles | `rigidccd`: testTiles |
| CCD crosses multiple narrow flush tiles in one descending step | `rigidccd`: testNarrowTiles |
| CCD still hits a raised 2 cm curb next to a flush tile | `rigidccd`: testEdges |
| CCD still stops bodies at a vertical wall standing on a tile | `rigidccd`: testEdges |
| CCD still stops head-on and grazing hits on standalone 1 cm slab | `rigidccd`: testEdges |

### sim/rigid/convex_glue_tests.blood (8)

| Case | Here |
| --- | --- |
| ConvexHull 3x3 inertia tensor matches analytic box within 1e-4 | `rigid`: testInertia |
| GJK/EPA exact separation, penetration, normal, and 4-point manifold | `rigid`: testHulls |
| SAP broadphase matches brute-force pairs identically | `rigid`: testPairs |
| 20-box stack settles and sleeps flat without collapsing | `rigid`: testTower |
| CCD stops fast bullet sphere from tunneling through 0.02 m thin wall | `rigidccd`: testBullet |
| Slider and SixDof joints enforce axes and limits | `rigid`: testAxes |
| glued concrete pillar stays intact undisturbed and shatters deterministically on impact | `fractureglue`: testPillar |
| CCD preserves safe_toi step time and integrates leftover multi-contact travel | `rigidccd`: testGlance, testChute |

### sim/rigid/rigid_tests.blood (13)

| Case | Here |
| --- | --- |
| box rests stably on a plane without drifting or sinking | `rigid`: testRest |
| three-box stack stays upright and settled | `rigid`: testStack |
| 15-axis angled OBB-OBB collision conserves linear momentum and never gains energy | `rigid`: testImpact |
| sphere and capsule collide cleanly with heightfield and OBB | `rigid`: testRound |
| sliding friction stops a box near v^2 / (2 mu g) | `rigid`: testFriction |
| frictionless sphere launches off a StaticTriMesh ramp on a ballistic arc | `rigid`: testRamp |
| fixed and hinge joints plastically bend and snap with JointBreakEvent | `rigid`: testBend, testHinge |
| vehicle rides up TriMesh ramp, hits parked vehicle, and is bit-exact deterministic | `rigid`: testCrash |
| wheel detaches when its joint breaks and presses down on dynamic OBBs | `rigid`: testDetach |
| joint angular-impulse break and yield stay consistent across 240 Hz and 480 Hz | `rigid`: testThresholds |
| no_collide_group and ignore_pair suppress sibling collisions | `rigid`: testIgnore |
| vehicle wakes on brake/handbrake changes and sleeps while holding handbrake | `rigid`: testParking |
| warm RigidWorld.step performs zero heap allocations and stays bit-exact | `rigid`: testMixed. Allocations are not counted |

### sim/sand/slope_ripples_tests.blood (5)

| Case | Here |
| --- | --- |
| seamless, target wavelength, and steeper lee slope | `sandripple`: relief |
| bit-identical across 1 worker and PoolTasks | `sand`: slumps |
| open edges drain sand and conserve total plus exited volume | `sand`: edges |
| slump converts resting sand in place without swelling or losing volume | `sand`: slumps |
| poured cones rest near repose_deg across cell scales | `sand`: scaled, edges |

### sim/sand/slope_tests.blood (9)

| Case | Here |
| --- | --- |
| validation and degenerate inputs | `sand`: faults |
| sand keeps its level at a drop and on both sides of a narrow rock | `sandsheet`: columns |
| a hollow fills from every side and never becomes a mound | `sand`: hollow |
| closed-edge volume conservation over 500 steps | `sand`: closed |
| a point pour comes to rest as a round cone near the angle of repose | `sand`: pourCone |
| hysteresis holds metastable slope and avalanches steep slope | `sand`: hold |
| rock step diverts flow and stays uncovered above sand line | `sandsheet`: block |
| sand sliding past a rock face leaves a smooth edge on it | `sandsheet`: edge |
| flow_depth carries a thick tongue at its own speed | `sand`: travel, faults |

### sim/surface_marks_tests.blood (4)

| Case | Here |
| --- | --- |
| bake_maps and bake_ruts are pure functions of t | `rigidmarks`: testTime |
| tire skid opacity scales with slip and normal load | `rigidmarks`: testSkid |
| RutField carves trench, raises both flank berms, and conserves volume | `rigidmarks`: testRut |
| soft-ground impact emits ClodSpawn and gouges/oil bake deterministically | `rigidmarks`: main |

### sim/waves/iwave_tests.blood (1)

| Case | Here |
| --- | --- |
| to_mesh vertices sit at cell centers matching sample_height | `waveripple`: vertices |

### sim/waves/ocean_coast_tests.blood (11)

| Case | Here |
| --- | --- |
| anisotropic EDT accuracy, normals, and outside-box falloff | `wavecoast`: distances |
| all-water and all-land beds stay finite with empty mist | `wavecoast`: distances, oneKind |
| default bake_view bit-identity and coastal worker invariance | `waveview`: coastLoops, light |
| shoaling boosts shallow waves and damping zeroes rock chop | `wavecoast`: shoals, distances |
| lacy surf foam, windward exposure, and submerged reef breaking | `waveview`: surf |
| shallow-water optics produces brighter teal-green glow | `waveview`: shallows |
| foam drift_m_s shifts aged history downwind and stretch alters lace | `wavefoam`: fading, laceMeans |
| exact loop periodicity for bake_coastal_view and surf_mist | `waveview`: coastLoops |
| invalid inputs fail validation cleanly | `wavecoast`: faults; `wavefoam`: faults; `waveoptics`: faults. **Added:** a bed with too few heights, and bad break ratio, exposure, foam warp, mist, stretch, drift and bed colour |
| border-touching land blends SDF continuously to open water | `wavecoast`: borders, distances |
| bake_coastal_view matches bake_view in deep water past land border | `waveview`: deepWater |

### sim/waves/ocean_spray_tests.blood (2)

| Case | Here |
| --- | --- |
| 1x sun multi-scatter and bubbles give jade backlit crests and dark troughs | `waveoptics`: jade |
| spawns ballistic wind-drifted 0.5-8 mm drops with exact loop wrap | `wavespray`: main |

### sim/waves/ocean_view_coverage_tests.blood (8)

| Case | Here |
| --- | --- |
| degenerate cameras and zero wind produce no NaN, invalid input fails | `waveview`: hardCameras |
| the grid fills the frame from a low lens whatever wave passes under it | `waveview`: carried |
| no wave uncovers the rim of the grid, however steeply the lens looks down | `waveview`: everyPitch, foamGlow |
| a slope of foam straight across the view leans the water only sideways | `waveview`: relief |
| ripples shorter than breaker_m fold without making foam | `wavefoam`: breakers |
| old foam opens up to lasting and fresh foam does not | `wavefoam`: oldAndFresh |
| foam stands proud of the water and lets part of the glow through | `waveview`: foamGlow |
| shutter_s shares one grid, widens roughness, and preserves exact loop | `waveview`: exposures, loops |

### sim/waves/ocean_view_tests.blood (5)

| Case | Here |
| --- | --- |
| mesh normal plus normal map reproduces directly filtered normal within 1 deg | `waveview`: normals |
| LEAN slope variance is conserved within 3 percent and roughness rises with distance | `waveview`: distance, hardCameras |
| exact loop, analytic decay after crest, and mean-preserving lace | `waveview`: loops, surf |
| zero scatter and sky is zero, flat sea is uniform, thin backlit crest beats thick | `waveoptics`: crests |
| water gives back no more light than it was given | `waveoptics`: evenSky, furnace |

### sim/waves/waves_surface_tests.blood (11)

| Case | Here |
| --- | --- |
| Furmidge pinning, sliding wet trail, and monotonic evaporation | `waverivulet`: pinning |
| coalescence conserves volume, accelerates, and stays bit-identical | `waverivulet`: merging |
| Inflow defaults to SI gravity and river speed | `riverflood`: main |
| low-damping curved pillar stays bounded and decays to t = 3.0 s | `waveripple`: pillar |
| Ocean, RippleField, and RivuletSim meshes emit bottom-up UV-V matching Field2D rows | `wave`: storm, uvs |
| bake_mesh normals stay aligned with displaced geometry and +Y on coarse grids | `wave`: normals |
| to_mesh builds closed outward-CCW asymmetric teardrops for sliding drops | `waverivulet`: teardrops |
| a clear wipe leaves a micron film with soft, irregular edges | `waverivulet`: films |
| a stretched meniscus has rounded shoulders and unit normals | `waverivulet`: meniscus |
| capillary_scale adds Elfouhaily sub-2 cm peak with exact dispersion and loop | `wave`: ripples |
| warm step reuses scratch buffers with zero heap allocations | `waverivulet`: pinning, merging |

### sim/waves/waves_tests.blood (5)

| Case | Here |
| --- | --- |
| 1D and 2D IFFT match naive inverse DFT within 1e-5 | `wave`: transforms |
| single-mode wave obeys exact capillary-gravity dispersion | `wave`: singleWave |
| loop_period_s produces seamless repeat at t = 0 and t = 4 | `wave`: looping, ripples |
| 4-cascade ocean is finite, +Y, non-tiling, and calm stays flat | `wave`: storm, kinds |
| centered drop is symmetric, reflects off obstacle, stays zero in solid, decays, deterministic | `waveripple`: drops, pools |

### sim/xpbd/cloth_contact_qa_tests.blood (9)

| Case | Here |
| --- | --- |
| 20-degree incline sticks velvet (mu=0.60) and slides silk (mu=0.25) | `xpbdsolver`: slope, main |
| stacked silk-on-linen settles without buzzing and uses per-material friction | `xpbdsolver`: stack |
| split-impulse gives zero bounce at e=0 and exact restitution at e>0 | `xpbdsolver`: bounces |
| to_mesh uses angle-weighted normals and non-+Y degenerate fallback | `xpbd`: normals |
| LRA caps pinned woven cloth sag and skips unpinned, rubber, and tearable cloth | `xpbdforce`: curtain |
| tear half-edge dedup is O(1), zero-alloc when untorn, and survives decode | `xpbdtear`: pull, tears |
| warm XpbdWorld.step performs zero heap allocations | `xpbdsolver`: velvetBox. Allocations are not counted |
| 32x32 velvet stepped-box drop settles dead with low yarn strain | `xpbdsolver`: velvetBox, rigid |
| weighted-hem velvet sphere-and-floor drape stays tight and low-jiggle | `xpbdsolver`: dome |

### sim/xpbd/cloth_qa_tests.blood (7)

| Case | Here |
| --- | --- |
| velvet drop-and-settle anti-jiggle (plane, box, and free hinge) | `xpbdsolver`: drop |
| Peirce cantilever bending length follows KES ordering | `xpbdforce`: drape |
| uniaxial warp/weft stays tight while 45-degree bias shears softer | `xpbdforce`: strips |
| tight-fold +/-pi dihedral and sheared sliver do not pop | `xpbdforce`: tight |
| plastic creep and bend damping are substep-invariant | `xpbdforce`: creep |
| rod twist accumulates lambda across solver iterations | `xpbdforce`: twisted, main |
| 2HB hysteresis stops dead, damping preserves free-fall and hard constraints | `xpbdforce`: ringing, drape |

### sim/xpbd/collision_tests.blood (8)

| Case | Here |
| --- | --- |
| sphere drape keeps triangle interiors and edges outside | `xpbdcontact`: onSphere |
| sharp box-edge drape prevents edge slicing | `xpbdcontact`: onBox |
| capsule and cylinder drape keeps cloth faces outside | `xpbdcontact`: onRounds |
| self-collision separates offset sheets and leaves flat cloth still | `xpbdself`: offsets |
| fabric presets follow physical drape hierarchy | `xpbdforce`: drape |
| triangle contacts and self-collision are bit-identical | `xpbdcodec`: main |
| self-collision catches fast vertex crossing > 2x thickness in one substep | `xpbdself`: fast |
| box contact normal is continuous across interior medial plane and edge | `xpbdcontact`: boxNormal, smallThings |

### sim/xpbd/fray_tests.blood (4)

| Case | Here |
| --- | --- |
| untorn cloth yields empty tear_edges and empty fray_mesh | `xpbdtear`: main |
| real tear records unique valid TearEdges and pinned unsplit adds zero | `xpbdtear`: tears |
| deterministic, shutter-coherent, and codec round-trip exact | `xpbdtear`: threads |
| UV weave alignment and closed-gap clamping | `xpbdtear`: weave |

### sim/xpbd/groom_rod_tests.blood (2)

| Case | Here |
| --- | --- |
| paired groom guide follows sagging rod in rest order with shutter and taper | `xpbdtailor`: guides. **Added:** the guide stays finite |
| invalid guide handle cannot partially append a rod | `xpbdtailor`: guides. **Added:** all of it |

### sim/xpbd/self_collision_edge_tests.blood (4)

| Case | Here |
| --- | --- |
| perpendicular thin ribbons stay separated on slow proximity and fast crossing | `xpbdself`: crossing |
| thin unequal-grid silk over linen on curved support stays separated and settles | `xpbdself`: silkOnLinen |
| oblique edge pass outside segment span does not false-trigger | `xpbdself`: crossing |
| friction, determinism, SimCache resume, zero warm allocs, and opt-out | `xpbdself`: rubbing |

### sim/xpbd/tailoring_tests.blood (5)

| Case | Here |
| --- | --- |
| add_cloth_grid unlocks diagonal bend hinge and keeps +/-45 bias symmetry | `xpbdtailor`: grids |
| semi-implicit aero never reverses v_rel in 40 and 60 m/s gusts | `xpbdtailor`: air |
| Mesh3D.tailored_cloth builds watertight outward-CCW shell with rolled hem and shutter coherence | `xpbdtailor`: shells |
| XpbdWorld.weight_hem scales border mass and bend compliance while keeping pins | `xpbdtailor`: hems, guides |
| add_cloth_isotropic builds near-equilateral sheet with exact bounds and UVs | `xpbdtailor`: even |

### sim/xpbd/weave_tests.blood (5)

| Case | Here |
| --- | --- |
| add_cloth_mesh holds along its threads and gives on the bias | `xpbd`: cuts |
| ClothMaterial.silk shears freely on the bias | `xpbd`: cuts. **Added:** the shear of silk |
| thread and bias edges take the compliance they are given | `xpbd`: threads |
| UV weave blends stiffness (1/alpha) and Rayleigh damping, not compliance | `xpbd`: threads |
| UV weave includes 2\*du\*dv\*dot(A, B) cross-term on sheared UVs | `xpbd`: crossed |

### sim/xpbd/wrinkles_tests.blood (3)

| Case | Here |
| --- | --- |
| folds give a squeezed cloth surface its length back, across the squeeze only | `xpbdtailor`: folds |
| the tilted normals of folds are the normals of the folded surface, sheared or not | `xpbdtailor`: folds |
| taut cloth stays smooth, folds follow the seed and bad input is refused | `xpbdtailor`: folds, badFolds. **Added:** the refusals |

### sim/xpbd/xpbd_tests.blood (13)

| Case | Here |
| --- | --- |
| draped silk vs leather over sphere and zero penetration | `xpbdcontact`: silkAndLeather |
| a sheet with millimetre edges swings from its pins without shaking apart | `xpbd`: swinging |
| spinning sphere imparts tangential twist via Coulomb friction | `xpbdcontact`: spinning |
| self-collision keeps stacked cloth layers separated | `xpbdcontact`: silkAndLeather, onBox, spinning |
| plastic bending retains crease while elastic silk recovers | `xpbd`: creases |
| cloth tears cleanly past tear_strain and stays intact below | `xpbdtear`: tears |
| over-stressed pinned-endpoint edges do not deactivate or count as tears | `xpbdtear`: main |
| pinned flag billows downwind with aerodynamic lift and flutter | `xpbd`: flag |
| dropped tet softbody bounces, stays inversion-free, and preserves volume | `xpbd`: jelly |
| cantilevered elastic rod sags with stiffness and relaxes twist | `xpbd`: rods |
| SimCache encode_state/decode_state resumes bit-identically | `xpbdcodec`: main |
| free-fall at 40 substeps stays within 0.1% at y = 0, 2, and 100 m | `xpbd`: freeFall, swinging |
| step_shutter clears a curved cylinder at 180-deg close and replays bit-identically | `xpbdcontact`: shutter |
