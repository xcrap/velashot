# motion

Time, easing, springs, keyframes, scripts, reels, events, takes and fields. Run `./velashot test clock motion seq`, then the same with `motionflow motiontime`, `motionkey motionpath`, `motionexpr motionbounds`, `motionfield seqreel`, `seqhash seqevent` and `seqtake`.

Everything here is a pure function of its arguments. The exceptions are the builders, which append to a vector that you pass, and the disk cache in `seqtake`.

## Coverage

| Upstream file | State | Notes |
| --- | --- | --- |
| core/ease.blood | done | `clock` |
| core/time_envelopes.blood | done | `clock` |
| core/time.blood | partial | `clock`. `Spec` lacks `trace_detail`, `temporal_merge` and `temporal_loop`, which only the path tracer reads. A struct holds eight fields. The typed ids and `Error` are not ported |
| core/rhythm.blood | done | `clock` |
| core/shot_window.blood | done | `clock` |
| core/glide_clock.blood | done | `clock` |
| core/time_map.blood | done | `motiontime` |
| core/track.blood | done | `seq` |
| core/dsl.blood | done | `seq`, with the spring presets in `motion` |
| core/reel.blood | done | `seqreel` |
| core/events.blood | done | `seqevent` |
| core/codec.blood | partial | `seqhash` has the hasher, digests and hex. The `Codec` trait and its encoders for each type are missing, because Vela has no traits. Takes and events are stored as words instead |
| core/solver.blood | done | `seqtake`. The traits became one step function over a state vector |
| core/take.blood | done | `seqtake`. `Take.remap` is `indexAt(take, motiontime.mapAt(map, t))` |
| core/bounds.blood | done | `motionbounds` |
| core/field.blood | done | `motionfield` |
| core/vec_field.blood | done | `motionfield` |
| core/luma.blood | done | `motioncolor`, tested in `tests/seq.vel` |
| core/anim/keyframes.blood | done | `motionkey` |
| core/anim/spatial.blood | done | `motionpath` |
| core/anim/expressions.blood | done | `motionexpr` |
| pkg/motion ease, spring, motion, motion_tokens | done | `clock` and `motion` |
| pkg/motion/flow.blood | done | `motionflow` |
| pkg/timeline time, shot_window | done | `clock` and `motiontime`. The conversions that report overflow are left out, and the ones that saturate are there |
| pkg/timeline edit_clock, time_ramp | done | `motiontime` |

These upstream tests are not ported:

- **Allocation tests.** They assert that sampling allocates nothing. Vela cannot measure that.
- **Seeded random tests.** The fixed numbers next to them are ported, and some of their laws.
- **Codec round trips by type.** There is no `Codec`.
- **`f32` overflow cases.** Doubles do not overflow there. Some are repeated near the limit of a double.

## Functions

Times are `u64` nanoseconds, or `i64` where they can be negative. `clock.Pose` holds a value `x` and its speed `v` per second. A script, timeline, track, take or field is one `vector` that you own. Treat its layout as private.

### clock

```vela
enum Curve { Linear, Smoothstep, CubicIn, ..., BackOut, Bezier }
ease(curve) handles(x1, y1, x2, y2) -> Ease       // also snapEase glideEase crispEase whipEase exitEase
easeAt(e, u) -> f64        easeEval(e, u) -> Pose
easeWindow(t, start, dur) -> f64       curveWindow(t, start, dur, e) -> f64
span(start, end) -> Span   impulse after early notBefore join spanNs
Stagger(start, gap, count) staggerAt(s, i) staggerSpan(s, itemNs)
Spec(width, height, fps, scale, samples, degrees, dark, deep)   hd1080p60 withSize shutter
Shutter(fps, samples, degrees)   subsampleNs(centre, k, s)   shutterWeight(kernel, k, n)
Grid(bpm, phase)   gridNs beatIndex beatPhase onBeat pulse
shotAt(cuts, t) -> Shot    poseNs shotSpan shotTap cutFrame
glideNs(shot, t, fps, k)   windowLoose(shot, t, fps, start, dur) looseOfMoves looseOfMovesShutter
order(keys, mut out)       // stable order of the keys, as indices
```

### motion, motionflow, motiontime

```vela
motion.Spring(duration, bounce)      motion.snappy() smooth() camera() tactile() jelly() ...
motion.enter(token) leave(token) -> Spring
motion.segment(spring, x0, v0, target) -> Segment     motion.pose(segment, seconds) -> clock.Pose
motion.retargetAt(spring, segment, seconds, target) -> Segment     motion.settleAfter(segment, eps)
motion.rest(x) -> Value   retarget(value, to)   advance(value, spring, dt, eps)   moving(value)

motionflow.through(mark, guides, mut reach) -> Result<u64>   at(reach, distance) fraction(reach, t)
motionflow.cross(mark, seconds, speed) join(from, depart, to, arrive) -> Result<Pulse>   position when

motiontime.rate(num, den) -> Result<Rate>   frameNs(rate, frame) frameAt(rate, t) frameCount(rate, dur)
motiontime.mapScale(mut map, factor) mapShift mapReverse mapLoop mapClamp   mapAt(map, t: i64) -> i64
motiontime.editCapture(mut edit, source, delivery, first) editPlay editRamp   editAt editExposure editWhen
motiontime.pin(mut ramp, output, source, rate)   rampCheck rampAt rampExposure rampCrossing speedRamp
```

### motionkey, motionpath, motionexpr

```vela
motionkey.key(mut keys, at, value, ease)       straight hold auto easy easyIn easyOut split continuous
motionkey.compile(keys, mut track)             at(track, t) -> f64    pose(track, t) -> clock.Pose
motionpath.key(mut keys, at, x, y, ease, handles)     straight auto bezier continuous
motionpath.compile(keys, mut track)            compileRoving(keys, roving, mut track) -> Result<bool>
motionpath.at(track, t) -> Point               pose(track, t) -> PointPose
motionexpr.when(t) offset(w, by) posterize(w, num, den) loopIn(w, loop, spans) loopOut(w, loop, spans) -> When
motionexpr.scalar(track, w) -> clock.Pose      point(track, w) -> motionpath.PointPose
```

### seq, seqreel, motioncolor

```vela
s = vector()
seq.begin(mut s)
x = seq.prop(mut s, "x", 0.0)                  // also rect(mut s, name, Rect) and tint(mut s, name, Rgba)
seq.springTo(mut s, x, 100.0, motion.snappy()) // also set easeTo setAt springAt easeAt, and rect.../tint...
seq.hold(mut s, clock.ms(500))                 // also seek overlap beat beatAt now length
seq.play(mut s, seq.softTap())                 // also chime sweep brush glideTone subLock playAt voice voiceAt
tl = vector()
seq.compile(s, mut tl)?
seq.at(tl, x, t)                               // also pose rectAt tintAt trackLoose
seq.beatNs(tl, name) -> Result<u64>            // also beatWindow findBeat beatCount duration
seq.sounds(s, mut offsets)   seq.sound(s, offset) -> Sound   seq.soundPath(s, offset) -> Result<string>

seqreel.begin(mut plan, fps)   add(mut plan, name, dur, Enter(kind, overlap))   addTrimmed
seqreel.activeAt(plan, t) -> Active            slot(plan, i) -> Slot   count length name
seqreel.sheet(mut s, name, frame, fill, rim) -> Sheet     frameAt fillAt rimAt easeTo springAt

motioncolor.srgb(r, g, b, a) -> Rgba           mix withAlpha luma packed over rgb
```

### seqhash, seqevent, seqtake

```vela
seqhash.putU64(mut h, x) putI64 putF64 putBool putText putBytes param(mut h, name, x)     // h = byteVector()
seqhash.finish(h) -> Digest   blake3(u8[], n) -> Digest   hex(d)   parse(s) -> Result<Digest>   equal

seqevent.event(ns, kind, a, b) -> Event        from(event, energy, source, seed) -> Event
seqevent.add(mut events, event, position, normal, velocity)     addAt(mut events, event, position)
seqevent.at(events, i) position normal velocity count merge filter inRange capped sorted

seqtake.solver(name, version, inputs) -> Solver        coupled(a, b, link)   hooked(a, hook)
seqtake.spec(duration, hz) -> Spec                     withPreroll withTail withSeed withCache
seqtake.record(solver, spec, width, mut state, step, mut take) -> Result<bool>
seqtake.recordCached(dir, solver, spec, width, mut state, step, mut take) -> Result<bool>
//   step: scoped fn(Step, mut vector, mut vector) -> Result<bool>, over the state and the events
//   a frame is the first `width` words of the state
seqtake.indexAt(take, t)  number(take, i, k)  word(take, i, k)  copyFrame  events  looped  mapped  columns
```

To continue a take in the next shot, fill the state with `copyFrame` of the last frame.

### motionbounds, motionfield

```vela
motionbounds.bounds(low, high) around(points) empty() -> Bounds
motionbounds.union intersect expand inside size center volume equal    put(mut words, b) get(words, at)

// Builders append to one vector and return the node.
motionfield.constant time x y z curve sphere box plane fbm stamps custom
motionfield.add sub mul min max clamp smoothstep remap scaled offset warp frozen
motionfield.vecConst xyz gravity wind curl vortex radial grid vecAdd vecScale
motionfield.colorConst colorRgb ramp colorMix
motionfield.at(f, node, p: vec.V3, t: i64) -> f64
motionfield.vecAt(f, node, p, t) -> vec.V3     colorAt(f, node, p, t) -> color.Rgb
motionfield.customAt(f, node, p, t, own)       // also customVecAt customColorAt
motionfield.digest(f, node) -> seqhash.Digest  put(mut h, f, node)
```

## Differences

- **Doubles.** Upstream computes in `f32` and Vela has no `f32`. Results agree within upstream's test tolerances, not bit for bit. Inputs that overflow `f32` stay finite here, so a few upstream cases that fall back to rest do not. A beat phase just before a beat stays just under one, where `f32` rounds it up.
- **Seeds.** Blood's `std.hash.mix64` is `num.mix64`. `motionfield` and `seqevent.capped` use it, so noise patterns and picked events follow upstream's seeds.
- **Digests and take files.** Numbers are hashed as `f64`. Digests differ from upstream, and a `.vtake` file cannot be read as a `.btake` or the other way round. BLAKE3 itself matches 12 published test vectors.
- **Takes.** A frame is a fixed number of words. A cache write that fails stops the program, because `host.write` does.
- **Fields.** Custom functions are passed when a field is read, not stored in it, so one field shares one function and tells its nodes apart by tag. `at` stops the program on a custom node.
- **Limits.** The two terms of a `Rate` and of `posterize` are below 2^32. `Spec` does not check its ranges.
- **Names.** `Bounds.contains` is `inside` and `Field.at_time` is `frozen`.

## Requests

- **host:** `rename(from, to)`. `seqtake.save` starts `mv -f` to replace a file atomically.
- **host:** a `write` that returns a `Result`, so that a full disk does not end a render that could go on without its cache.
- **texture:** `texture.Rgba` and `motioncolor.Rgba` are the same record. One package should own it.
- **core/math/scalar.blood** (`fract01`, `remap`, `remap_clamped`) is in no work package that I know of. It fits `num`.

## Language gaps

These are not in `LANGUAGE_GAPS.md`.

```vela
fn build() -> Result<vector> {           // [result_type] a Result can carry text, a Blob, a number, a bool, an enum or a struct
b = a                                    // [buffer_copy] buffers cannot be copied, pass a loan or move an owner
each(fn(e) { return e == 1 })            // [syntax_error] Expected '[', found '('
fn contains(a: u64) -> bool              // [reserved] 'contains' is a built-in function
```

- **Fallible builders.** A function that builds a buffer and can fail needs a `mut` parameter and a `Result<bool>`, and has to clear the buffer first.
- **Copies.** Each copy is a loop that pushes one word at a time.
- **Closures.** One that captures nothing still needs `fn[]`. The message does not say so.
- **Reserved names.** `contains` and `vectors` are taken too. The compiler reports it only at the definition, so an API has to be renamed late.
