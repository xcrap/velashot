# character

Rigs, poses, inverse kinematics, contacts, walking, skinning and their measures. Every upstream file is ported, in 36 packages.

## Coverage

| Upstream file | State | Notes |
| --- | --- | --- |
| rig/math3.blood | done | `rig`. Rotations are quaternions |
| rig/body.blood | done | `rig` |
| rig/performance_rig.blood | done | `rig` |
| rig/signal.blood | done | `rigsignal` |
| rig/temporal.blood | done | `rigsignal` |
| rig/identity.blood | done | `rigmarks` |
| rig/fingers.blood | done | `righand` |
| rig/pronation.blood | done | `rigforearm` |
| rig/forefoot.blood | done | `rigfoot` |
| rig/viseme.blood | done | `rigspeech` |
| rig/bones.blood | done | `rigbones` |
| rig/puppet.blood | done | `rigpuppet` |
| rig/puppet_graph.blood | done | `rigpuppet` |
| rig/performance.blood | done | `rigtake` |
| rig/style.blood | done | `rigstyle` |
| solve/camera.blood | done | `solvecamera` |
| solve/camera_bg.blood | done | `solvecamera` |
| solve/supports.blood | done | `solvefloor` |
| solve/supports_anchor.blood | done | `solvefloor` |
| solve/ground.blood, ground_detect.blood, ground_leg.blood, ground_solve.blood | done | `solveground` |
| solve/direct_fit.blood | done | `solvefit` |
| solve/direct_targets.blood | done | `solvefit` |
| solve/retarget.blood | done | `solveretarget`; `rebind` is in `skin` |
| solve/task_solve.blood | done | `solve` |
| solve/direct.blood, direct_stages.blood | done | `solvedirect` |
| solve/direct_rig.blood | done | `solvepose`, `solvedirect` |
| solve/direct_json.blood | done | `solvejson` |
| motion/locomotion.blood | done | `locomotion` |
| motion/locomotion_travel.blood | done | `locomotion` |
| motion/mechanics.blood | done | `locomotionlimb` |
| motion/rapid.blood | done | `locomotionrapid` |
| motion/rapid_foot.blood | done | `locomotionrapid` |
| motion/flight.blood | done | `locomotionflight` |
| motion/dynamics.blood | done | `locomotionforce` |
| motion/dynamics_report.blood | done | `locomotionforce` |
| motion/physics.blood | done | `locomotionphysics` |
| motion/behavior.blood | done | `locomotionbeats` |
| mesh/bvh.blood | done | `skinbvh` |
| mesh/bvh_export.blood | done | `skinbvh` |
| mesh/kite.blood | done | `skinbody` |
| mesh/kite_mesh.blood | done | `skinbody` |
| mesh/skin_carton.blood | done | `skincarton` |
| mesh/mannequin.blood | done | `skinfit` |
| mesh/skin.blood | done | `skin` |
| mesh/skin_glb.blood | done | `skin` |
| eval/accuracy.blood | done | `solvescore` |
| eval/benchmark.blood | done | `solvebench` |
| eval/benchmark_report.blood | done | `solvebench` |
| eval/measured.blood | done | `solvefit` |
| eval/godot_check.blood | done | `skincheck` |
| eval/godot_check_json.blood | done | `skincheck` |
| eval/occlusion_bench.blood | done | `solvehide` |

The `*_tests.blood` files are ported in the test of each package. All eight cases of `eval/parity_tests.blood` are there too: signals in `rigsignal`, splines in `skinfit`, then `solveretarget`, `locomotionforce`, `locomotion`, `solveground`, `solve` and `skinbvh`.

## Functions

`R` is `Result<bool>`, `x[]` a `u64[]` and a parameter without a type an `f64`. The formats are those of package `rig`:

- Points are three doubles for each item and turns are unit quaternions of four, read with `rig.at` and `rig.turnAt`. Joint `j` of frame `f` is item `f * rig.JOINTS + j`.
- Marks are the 33 landmarks of a filmed body, made by `rig.marks`. A table is a matrix of package `linalg`. A run is a pair of a first frame and one past the last.
- Contacts are one byte for each frame with `rig.LEFT`, `rig.RIGHT` and `rig.GRIP`. A mask of feet has a left and a right byte for each frame instead.
- The caller makes every output buffer at its full size. An empty list stands for something absent.

The shortest way to a figure that walks: `rigstyle.direct`, then `solve.task`, then `skin.poseInto`. The shortest way from a film: `solvejson.take`, `solvedirect.reconstruct`, `solvejson.write`.

### Poses

**rig**

```vela
finite(x) -> bool
roundEven(x) -> f64
list(v vector) -> u64[]
copy(v[]) -> u64[]
fixed(x, decimals: u64) -> string
decimal(x) -> string
at(p[], i: u64) -> vec.V3
put(mut p[], i: u64, v: vec.V3)
unit(a: vec.V3) -> vec.V3
distance(a: vec.V3, b: vec.V3) -> f64
angle(a: vec.V3, b: vec.V3) -> f64
struct Quat { x, y, z, w }
still() -> Quat
turnAt(g[], i: u64) -> Quat
putTurn(mut g[], i: u64, q: Quat)
turns(count: u64) -> u64[]
times(a: Quat, b: Quat) -> Quat
inverse(q: Quat) -> Quat
turn(q: Quat, v: vec.V3) -> vec.V3
unturn(q: Quat, v: vec.V3) -> vec.V3
col(q: Quat, i: u64) -> vec.V3
fromCols(a: vec.V3, b: vec.V3, c: vec.V3) -> Quat
fromVector(v: vec.V3) -> Quat
toVector(q: Quat) -> vec.V3
euler(axes string, a, b, c) -> Quat
toZxy(q: Quat) -> vec.V3
nearestTurn(m[], mut out[]) -> linalg.Problem
swing(source: vec.V3, dest: vec.V3) -> Quat
enum Joint { Hips, Spine, Chest, Head, LeftArm, LeftForeArm, LeftHand, RightArm, RightForeArm, RightHand, LeftUpLeg, LeftLeg, LeftFoot, LeftToeBase, RightUpLeg, RightLeg, RightFoot, RightToeBase, Root, LeftClavicle, RightClavicle, Box }
jointName(j: u64) -> string
jointIndex(name string) -> u64
enum Contact { Left, Right, Grip }
struct Contacts { left: bool, right: bool, grip: bool }
contacts(flags: u64) -> Contacts
contactFlags(c: Contacts) -> u64
parent(j: u64) -> u64
ordered(i: u64) -> u64
offset(j: u64) -> vec.V3
offsets() -> u64[]
bind() -> u64[]
restOf(offs[]) -> u64[]
forward(g[], offs[], base: u64, mut p[])
placed(p[], g[], base: u64, j: u64, off: vec.V3) -> vec.V3
runs(mask u8[], mut out vector)
marks(frames: u64, count: u64) -> u64[]
mark(a[], f: u64, j: u64, c: u64) -> f64
setMark(mut a[], f: u64, j: u64, c: u64, v)
markPoint(a[], f: u64, j: u64) -> vec.V3
```

**rigsignal**

```vela
enum Pad { Nearest, Reflect }
gaussian(xs[], sigma, pad: Pad) -> u64[]
gaussianColumns(m[], sigma, pad: Pad) -> u64[]
uniform(xs[], size: u64, pad: Pad) -> u64[]
percentile(xs[], q) -> f64
median(xs[]) -> f64
percentileFilter(xs[], percent, size: u64) -> u64[]
unwrap(xs[], period) -> u64[]
interp(x[], xp[], fp[]) -> u64[]
gradient(xs[], dt) -> u64[]
savgol(xs[], window: u64, order: u64, derivative: u64, delta, mut out[]) -> R
pchip(xp[], yp[], x[]) -> u64[]
peaks(xs[], prominence, apart, mut out vector)
hull(points[], mut out vector)
constrain(raw[], fixed[], mask u8[], fps, mut out[]) -> R
smooth(values[], fps, seconds, mut out[]) -> R
settle(mut u[], dirs: u64, mut root[], fps) -> R
twist(uv[], fps, mut out[]) -> R
aimHead(marks[], fallback[], fps, mut out[]) -> R
```

**rigtake**

```vela
enum Curve { Linear, Smooth }
start(mut take vector, joints: u64, fps: u64, curve: Curve) -> R
add(mut take vector, flags: u64, points[]) -> R
check(take[]) -> R
setCurve(mut take[], curve: Curve)
durationNs(take[]) -> u64
sampleNs(take[], sample: u64) -> u64
loopAt(take[], ns: u64) -> u64
jointAt(take[], joint: u64, ns: u64) -> vec.V3
velocity(take[], joint: u64, ns: u64) -> vec.V3
poseAt(take[], ns: u64, mut out[])
contactsAt(take[], ns: u64) -> rig.Contacts
holds(take[], which: rig.Contact, ns: u64) -> bool
spans(take[], which: rig.Contact, mut out vector)
```

**rigstyle**

```vela
struct Carry { name: string, kg, width, height, depth, scale }
struct Direction { fatigue, distance, tempo, exaggeration, anticipation }
enum Preset { Light, Heavy, Oversized, Mini, Exhausted }
named(name string) -> Result<Preset>
carry(p: Preset) -> Carry
direction(p: Preset) -> Direction
check(c: Carry, d: Direction) -> R
struct Phrase { steps: u64, load, bulk }
direct(curves vector, source[], fps: u64, c: Carry, d: Direction, mut beats[], mut signals vector) -> Result<Phrase>
movement(signals vector, beats[], p: Phrase, c: Carry, d: Direction, mut moves[], mut contacts u8[]) -> R
```

### 2D characters and faces

**rigbones**

```vela
struct Bone { length, rest, min, max, parent: u64, x, y }
free(length, rest) -> Bone
add(mut bones vector, b: Bone) -> u64
struct Pose { headX, headY, tipX, tipY, local, world }
poses(count: u64) -> u64[]
poseAt(list[], i: u64) -> Pose
forward(root: Point, bones vector, mut list[]) -> R
enum Bend { Positive, Negative }
struct Reach { bend: Bend, stretch: bool, softness }
plain() -> Reach
reach(root: Point, target: Point, upper, lower, how: Reach, mut list[]) -> R
```

**rigpuppet**

```vela
enum Driver { Fixed, Target, Bone }
pin(mut pins vector, vertex: u64, driver: Driver, index: u64)
bind(points[], faces[], pins vector, poses[], mut out vector) -> R
deform(m[], targets[], poses[], mut out[]) -> R
```

**rigspeech**

```vela
enum Viseme { Rest, Mm, Fv, Th, Dd, Ch, Ee, Eh, Ah, Oh, Ooh, Aside }
wordVisemes(word string, mut out vector)
struct Cue { viseme: Viseme, blink: bool }
cueAt(track u8[], i: u64) -> Cue
struct Options { leadIn, lead, pause, blinkInterval, seed: u64 }
options() -> Options
build(words stringVector, times vector, seconds, fps: u64, o: Options) -> u8[]
aside(mut track u8[], at, hold, fps: u64)
```

### Hands, feet and identity

**righand**

```vela
jointName(j: u64) -> string
check(hands[], seen u8[], frames: u64) -> R
exchange(mut hands[], mut seen u8[], edits vector)
solve(hands[], seen u8[], mut g[], fps, level: rig.Quat, motions[], mut bends[], mut valid u8[]) -> R
turns(bends[]) -> u64[]
```

**rigforearm**

```vela
struct Summary { observed, median, p95, most, wristMedian, wristP95, clamped: u64, drift }
summaryAt(s[], side: u64) -> Summary
apply(p[], mut g[], valid u8[], fps, mut rolls[], mut summaries[]) -> R
```

**rigfoot**

```vela
tucked(marks[], inside u8[], scale, fps, masks u8[], mut pads u8[], mut pitch[]) -> bool
rock(p[], mut g[], mut feet[], mut contact u8[], mut masks u8[], pads u8[], pitch[], fps, mut follow[]) -> R
alignShin(p[], mut g[], j: u64, weight[])
```

**rigmarks**

```vela
enum Group { Wrists, Arms, Ankles, Legs }
enum Finding { LowLeft, LowRight, Overlap, Swap }
addEdit(mut edits vector, g: Group, start: i64, stop: i64)
review(marks[], mut out vector) -> R
found(reviewed vector, joint: u64, what: Finding, mut out vector)
exchange(marks[], edits vector, mut out[]) -> R
```

### Solving

**solve**

```vela
task(signals vector, beats[], s: rigstyle.Phrase, c: rigstyle.Carry, d: rigstyle.Direction, mut p[], mut g[], mut contacts u8[]) -> R
arms(moves[], beats[], s: rigstyle.Phrase, c: rigstyle.Carry, d: rigstyle.Direction, contacts u8[], mut p[], mut g[]) -> R
legTurn(axis: vec.V3) -> rig.Quat
armTurn(axis: vec.V3, normal: vec.V3, side) -> rig.Quat
struct Poise { rise, crouch, reach, payload, walking, breath, slump, brace }
poise(moves[], beats[], d: rigstyle.Direction, f: u64) -> Poise
```

**solveretarget**

```vela
struct Profile { legs, torso, arms, shoulders, hips, thighShare, upperArmShare }
enum Build { Tall, Compact, Stylized }
preset(b: Build) -> Profile
named(name string) -> Result<Profile>
profile(text string) -> Result<Profile>
shape(s: Profile, mut offs[]) -> R
struct Target { legScale, trunkPitch, pelvisDrop }
struct Reach { joint: u64, samples: u64, metres }
reachAt(reach[], i: u64) -> Reach
transfer(p[], g[], offs[], left u8[], right u8[], fps, mut out[], mut rot[], mut reach[]) -> Result<Target>
```

**solvecamera**

```vela
calibration(width: u64, height: u64, focalX, focalY, centerX, centerY, metres) -> u64[]
setUp(mut c[], x, y, z)
setDistortion(mut c[], k1, k2, p1, p2, k3)
camera(config[], width: u64, height: u64, mut out[]) -> R
rays(c[], pixels[], mut out[]) -> R
raysMasked(c[], pixels[], mut rays[], mut valid u8[])
project(c[], world[], mut pixels[]) -> R
seed(c[], rays[], model[], contacts u8[], ankles[], sole, mut root[], mut hits[]) -> R
toFloor(c[], v: vec.V3) -> vec.V3
toLens(c[], v: vec.V3) -> vec.V3
level(c[]) -> rig.Quat
struct Shot { frames: u64, width: u64, height: u64, fps, orientation: i64, sourceFps }
struct Track { version: i64, model: string, width: u64, height: u64, from: i64, to: i64 }
background(shot: Shot, times[], track: Track, rows[], mut motions[]) -> R
steady(motions[], marks[], mut out[]) -> R
restore(motions[], pixels[], count: u64, mut out[]) -> R
```

**solvefloor**

```vela
masks(frames: u64) -> u8[]
present(m u8[], slot: u64) -> bool
on(m u8[], slot: u64, f: u64) -> bool
detect(marks[], inside u8[], scale, fps) -> u8[]
roll(foot[], rot[], heel u8[], toe u8[], flat u8[], fps, mut out[]) -> R
kneel(mut p[], feet[], m u8[], fps, offs[], mut poles[]) -> Result<u64>
palms(mut p[], mut g[], m u8[], fps, offs[]) -> R
struct Patch { slot: u64, first: u64, count: u64, error }
report(p[], g[], m u8[], mut patches vector, mut intervals vector)
patchAt(patches[], i: u64) -> Patch
brace(p[], mut g[], m u8[], mut bends[])
```

**solveground**

```vela
struct Style { fps, steady: bool, anatomical: bool }
struct Planted { shift, supported: u64, travel, clearance, calibrated: bool }
detect(marks[], scale, inside u8[], fps, camera[], anatomical: bool, rapid: bool, mut contact u8[], mut score[], mut air[]) -> R
soleDirections(marks[], scale, inside u8[], camera[]) -> u64[]
plant(mut p[], mut g[], mut contact u8[], mut masks u8[], air[], directions[], style: Style, camera[], pads u8[], pitch[], release[], flexion[], trust[], offsets[], mut soles[], mut toes u8[]) -> Result<Planted>
floorHeight(p[], g[]) -> u64[]
```

**solvefit**

```vela
struct Capture { version: u64, width: u64, height: u64, fps: u64, hasRoot: bool, edited: bool, rapid: bool }
struct View { scale, originX, originY, bridged: u64 }
struct Style { fps, steady: bool, body: bool, observed: bool }
observe(c: Capture, raw[], edits vector, motions[], mut marks[], mut good u8[], mut inside u8[], mut review vector, mut swaps vector, mut rejected vector, mut legs vector, mut arms vector) -> R
targets(c: Capture, marks[], good u8[], mut target[], mut confidence[], mut model[], mut inference[]) -> Result<View>
fit(target[], confidence[], model[], contacts u8[], inference[], camera[], shape[], transfer[], style: Style, mut out[]) -> Result<linalg.Minimum>
measureBones(camera[], pixels[], confidence[], model[], contacts u8[], fps, bones u8[], mut ratios[]) -> R
restRig(ratios[], mut rest[], mut offs[]) -> R
levelModel(model[], joints: u64, camera[], contacts u8[], fps, mut out[]) -> Result<f64>
supportDepth(hits[], contacts u8[], forward: vec.V3, fps, mut out[]) -> R
```

**solvepose**

```vela
struct Style { fps, steady: bool, body: bool, refine: bool }
build(q[], confidence[], marks[], offsets[], s: Style, mut p[], mut g[]) -> R
```

**solvedirect**

```vela
reconstruct(c: solvefit.Capture, raw[], hands[], seen u8[], edits vector, motions[], calibration[], provider string, prior[], options: u64, mut p[], mut g[], mut report vector) -> R
has(report vector, part: Part) -> bool
part(report vector, which: Part) -> u64[]
word(report vector, part: Part, i: u64) -> u64
number(report vector, part: Part, i: u64) -> f64
keep(mut report vector, part: Part, words[])
```

**solvejson**

```vela
struct Take { width: u64, height: u64, fps: u64, hasRoot: bool, start, orientation: i64, sourceFps, hasHands: bool }
take(doc string, mut marks vector, mut hands vector, mut seen vector, mut times vector) -> Result<Take>
edits(doc string, mut out vector) -> R
capture(t: Take, edited: bool, rapid: bool) -> solvefit.Capture
shot(t: Take, frames: u64) -> solvecamera.Shot
flags(words vector) -> u8[]
write(report vector, start, provider string) -> string
```

### Movement

**locomotion**

```vela
swingPath(raw[], goal[], mask u8[], fps, duration, mut out[]) -> R
stabilize(mut p[], contact u8[], fps, mut anchors[]) -> R
hinge(p[], mut g[], hip: u64, ray[], bend[])
measure(camera[], pixels[], goal[], contacts u8[], fps, sole, mut out[]) -> R
legBends(marks[], fps, mut angle[], mut confidence[])
travel(feet[], valid u8[], mut contact u8[], camera[], fps, sole, mut air[]) -> R
```

**locomotionrapid**

```vela
clean(raw[], fps, manual: bool, mut out[], mut swaps vector, mut rejected vector, mut legs vector, mut arms vector) -> R
bridge(values[], valid u8[], fps, torso, mut out[], mut trust[])
settle(mut u[], dirs: u64, mut root[], fps) -> R
shortPlants(marks[], scale, valid u8[], inside u8[], fps, mut out u8[])
pushOff(marks[], scale, inside u8[], contact u8[], fps, mut pitch[]) -> bool
roll(mut feet[], mut g[], contact u8[], pitch[], fps) -> R
```

**locomotionlimb**

```vela
proportions(bones u8[], target[], model[], confidence[], mut ratios[])
limitBends(mut q[], frames: u64, fps) -> R
clavicle(chest[], arm[], side, fps, mut out[]) -> R
effort(p[], fps, mut left[], mut right[])
aimSpine(mut p[], mut g[], frames: u64, chest[], shoulders[], offsets[])
aimArm(mut p[], mut g[], frames: u64, arm: u64, target[], confidence[], fps) -> R
```

**locomotionflight**

```vela
struct Flight { supported: u64, air: u64, corrected: u64, most, clearance }
struct Arc { start: u64, stop: u64, before, after, spreadBefore, spreadAfter, most, saturated: bool }
correct(mut p[], g[], held u8[], mut soles[], fps, visible u8[], heights[], mut arcs vector, mut rejected vector) -> Result<Flight>
supported(contact u8[], toes u8[], masks u8[]) -> u8[]
arcAt(arcs vector, i: u64) -> Arc
reasonNames(reasons: u64) -> string
```

**locomotionbeats**

```vela
enum Beat { Start, Grasp, Stand, Lower, Release, Finish }
enum Channel { Hands, Hips, Bend, Roll, Head, Stride, Advance }
checkTake(marks[], fps: u64) -> R
reduce(marks[], fps: u64, root[], mut beats[], mut curves vector) -> Result<f64>
```

**locomotionforce**

```vela
struct Load { kilograms, scale, fatigue }
curve(curves[], f: u64, which: u64) -> f64
centre(curves[], f: u64) -> vec.V3
analyze(p[], g[], fps, load: Load, left u8[], right u8[], grip u8[], mut curves[], mut report vector) -> R
total(report vector, which: u64) -> f64
struct Stats { min, max, mean, rms, p95, peakFrame: u64, peakSeconds }
stats(report vector, which: Measure) -> Stats
struct Suspect { startFrame: u64, endFrame: u64, peakFrame: u64, startSeconds, endSeconds, peakSeconds, severity, reasons: u64 }
suspect(report vector, i: u64) -> Suspect
reasons(bits: u64) -> string
```

**locomotionphysics**

```vela
enum Part { Sole, ToePad, Toe, Heel, Palm, Knee }
contactBit(part: Part, side: u64) -> u64
struct Verdict { p95, worstFrame: u64 }
analyze(p[], g[], fps, scale, support[], mut out[]) -> Result<Verdict>
```

### Skins and files

**skin**

```vela
body(scale) -> u64[]
carrier(scale, w, h, d, kg, mut out vector) -> R
pose(s[], p[], g[], frame: u64) -> u64[]
poseInto(mut m[], s[], p[], g[], digits[], frame: u64)
meshOf(s[]) -> u64[]
weld(s[]) -> u64[]
rebind(mut s[], rest[], offsets[]) -> R
encodeCarry(p[], g[], fps: u64, c: rigstyle.Carry, d: rigstyle.Direction, contacts u8[]) -> Result<Blob>
encodeCapture(s[], mannequin: bool, p[], g[], fps: u64, contacts u8[], listed: u64, digits[], rest[], offsets[]) -> Result<Blob>
```

**skinbody**

```vela
kite(mut s vector)
skinOf(soup vector, scale) -> u64[]
```

**skincarton**

```vela
carton(w, h, d, kg, mut soup vector) -> R
```

**skinfit**

```vela
fit(raw[], names stringVector, accent u8[], articulated: bool, mut grown vector) -> R
bendShoes(mut s[], left: bool, right: bool)
```

**skinbvh**

```vela
struct Window { start, seconds, whole: bool, fps }
struct View { width: u64, height: u64, frameHeight, azimuth, elevation, follow }
struct Capture { frames: u64, scale, frameTime, start, duration, pixelsPerMetre, mirrored: bool }
parse(s string, mut names stringVector, mut clip vector) -> R
world(names stringVector, clip[], times[], mut p[], mut hips[]) -> Result<Scale>
capture(names stringVector, clip[], w: Window, v: View, mut marks vector, mut root vector) -> Result<Capture>
describe(names stringVector, clip[], mut out[]) -> R
write(p[], g[], offsets[], fps) -> Result<string>
```

### Measures

**solvescore**

```vela
score(p[], truth[], valid u8[], fps, labels[], predicted u8[], up: vec.V3, mut report[]) -> R
stats(report[], row: u64) -> Stats
lag(report[], limb: u64) -> Lag
locks(report[]) -> Locks
```

**solvebench**

```vela
score(reference string, fit string, observations string, mut report vector, mut words stringVector) -> R
jsonOf(report vector, words stringVector) -> string
run(reference string, fit string, observations string) -> Result<string>
support(reference string, motion string) -> Result<Support>
```

**solvehide**

```vela
struct Window { group: rigmarks.Group, side: u64, start: u64, length: u64 }
windows(marks[], width: u64, height: u64, fps: u64, lost: bool, seconds, mut out vector)
hide(marks[], seen u8[], width: u64, height: u64, fps: u64, w: Window, mut hidden[], mut there u8[], mut joints vector, mut truth vector, mut fast vector) -> R
measure(c: solvefit.Capture, marks[], hands[], seen u8[], w: Window, clip: u64, mut samples vector) -> R
struct Stats { count: u64, median, p90 }
stats(errors[]) -> Stats
write(names stringVector, list vector, samples vector) -> string
```

**skincheck**

```vela
readMotion(s string, mut motion vector) -> R
audit(fit string, motion vector, runtime string, mut passed u8[], mut details stringVector) -> R
auditReport(c: Case, version string, code: i64, passed u8[], details stringVector, raw string, path string) -> string
```

Options of `solvedirect.reconstruct` are bits: `GROUNDED STEADY ACTOR BODY PATCHES OBSERVED REFINE BALLISTIC`. Its report is a list of the parts in `enum Part`.

## Differences

General:

- Rotations are quaternions, not matrices, and points are `f64` where upstream has `f32` (`rig/bones`, `rig/puppet`, `rig/viseme`).
- An upstream list of records is one buffer or `vector` with a fixed number of words for each record. Functions that returned a list fill one.
- Error texts are upstream's. Where a format changed, a size error has its own text. Error enums with a position read as text, such as `Topology at 1`.
- Upstream asserts that some calls allocate nothing. Vela cannot measure that, so those asserts are not ported.

By package:

- `solvedirect`: a degenerate body axis fails where it is made, with upstream's text. Upstream finds it later from the determinant, so another error could come first. `background` runs in the caller, and `rapid` and `edited` are fields of `solvefit.Capture`.
- `solvefit`: upstream's `direct_targets` is two functions, `observe` and `targets`.
- `solvefloor.blend` is a closed form of upstream's SVD projection and agrees to 1e-12. Its floor line skips values that are not finite.
- `rigfoot.alignShin` and `locomotion.hinge` expect the bend direction square to the limb. `rigforearm` works on the 22 joints only.
- `locomotionflight.correct` takes one support mask, and gives its reasons as bits.
- `rigpuppet`: the layout of a bound mesh is private. Upstream's memory budget options are gone.
- `skinbvh.capture` takes a parsed clip. `solvebench` takes JSON text. `skincheck` writes `null` for an engine without a version.
- `skincarton`: 25 of the printed triangles wind against their normals, as they do upstream.
- GLB files name `Kite / velashot performance` as their generator.

## Measurements

Apple M-series, one core, other work running. A pose is one frame of 22 joints.

| What | Time |
| --- | --- |
| `solve.task`, a carry take | 2.3 µs a pose |
| `solvedirect.reconstruct`, 79 frames | about 700 µs a pose |
| of that, `solvefit.fit` | 411 to 728 µs a frame |
| `solveground.plant`, 51 frames at 25 fps | 316 µs a frame, 400 steady |
| `solveground.plant`, 121 frames at 60 fps | 1,638 µs a frame, 2,118 steady |
| `solveground.plant`, 241 frames at 120 fps | 6,116 µs a frame, 6,781 steady |
| `solveground.detect` | 1.1 µs a frame |
| `skin.poseInto`, 8,088 vertices | 97 µs |
| the same with the box, 10,876 vertices | 128 µs |

- Planted soles slide 0 mm after `plant`. Before it they slide 16 mm on the parity take and 25 mm on a staggered jump.
- Against upstream's reference take, the pelvis differs by 0.10 mm and the left knee by 0.35 mm. The tolerance is 1 mm.
- On a synthetic jump at 30 fps, `detect` sees take-off two frames late and landing two frames early.
- `solvedirect` gives a median error of 0.0959 px on upstream's film, the same as scipy, and a 90th percentile of 0.1033 px where scipy has 0.1036.
- In `solvehide`, an arm hidden for 5 of 79 frames comes back within 0.11 px. For 12 frames it is 3.52 px steady and 0.28 px rapid.

Not verified:

- No real footage was used. There is none in upstream's tests.
- Upstream has no numbers for the camera, rapid, patch, ballistic and hand paths of the reconstruction. They are tested by what must hold: links keep their length, soles stand still, and pixels and bone lengths come back.
- No GLB was opened in a viewer. `tests/skin.py` plays them by the rules of glTF instead.
- `skinfit` was tested on small made-up meshes, and `skin.rebind` with the `tall` build only.
- `locomotion.stabilize` solves a dense system, so its time grows with the cube of the frames. It was not timed.

## Requests

- **`linalg.subspacePoint`:** it rebuilds a product over all free variables in every iteration. That is about 65% of `solvefit.fit` and half of `solveground.plant`. Updating the product instead would speed up both.
- **ARCHITECTURE.md:** a Skin is a Mesh with colours whose header uses three more words: 5 is the offset of the joints, 6 of the weights, and 7 the number of bones. Please add them to the Mesh layout.
- **`meshio.decimal`:** 12% of numbers with 16 or more digits read back one step off in the last place. `projectdocnum.read` is exact.

## Language gaps

- A function cannot return a list in a `Result`. It has to fill a buffer from the caller:
  `fn project(...) -> Result<u64[]>` gives `[result_type] a Result can carry text, a Blob, a number, a bool, an enum or a struct`.
- `text` takes no bool: `text(true)` gives `[type_mismatch] text requires a number, found bool`.
- `==` does not compare records: `[type_mismatch] expected u64, found rig.Quat`.
- A program cannot have the name of a package it imports: `[import_cycle] cyclic import: X -> X`.
- The length of a text inside a `Result` needs a local: `s.value.len` gives `[nested_field] assign 's.value' to a local before using its 'len'`.
