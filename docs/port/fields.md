# fields

Noise, color, 3D layer space and linear algebra. Run `./velashot test color linalg noise space`, which takes about 4 seconds.

## Coverage

| Upstream file | State | Notes |
| --- | --- | --- |
| core/noise/perlin.blood | done | Value and Perlin noise in 2, 3 and 4 dimensions, with slopes |
| core/noise/noise_simplex.blood | done | |
| core/noise/cellular.blood | done | `worley4` returns one site per call |
| core/noise/fractal.blood | done | Sums, domain warps and curl |
| core/noise/fractal_noise.blood | done | All 17 looks of the After Effects effect |
| core/noise/periodic.blood | done | |
| core/noise/wiggle.blood | done | |
| core/color/rgb.blood | done | |
| core/color/primaries.blood | done | |
| core/color/correction.blood | done | |
| core/color/curve.blood | done | |
| core/color/cube.blood | done | |
| core/space/transform.blood | done | |
| core/space/layer.blood | done | |
| core/space/camera.blood | done | |
| core/space/project.blood | done | |
| core/space/corner_pin.blood | done | |
| core/math/scalar.blood | done | In `linalg` |
| core/math/linalg.blood | done | |
| core/math/linalg_decomp.blood | done | |
| core/math/linalg_solvers.blood | done | |
| core/math/lbfgsb.blood | done | |
| core/math/lbfgsb_linesearch.blood | done | |
| core/math/rational.blood | done | In `linalg` |

Blood's own `pkg/noise` is left out, because nothing in Bloodshot's `src` calls it. Its published simplex values for seed 42 serve as an extra check. Its Gabor noise and its cell identities have no Vela version.

## Functions

A seed is a `u64` of which the low 32 bits count. Buffers of doubles are `u64[]` written with `floatBits`.

### noise

None of the functions called for each pixel allocates. Times are nanoseconds per call on an M4 Pro that was also running other work.

| Function | Returns | ns |
| --- | --- | --- |
| `value2(seed, x, y)`, `value3`, `value4` | `Sample{value x y z w}`, the value and its slopes | 12, 18, 37 |
| `perlin2(seed, x, y)`, `perlin3`, `perlin4` | `Sample` | 21, 49, 130 |
| `perlin2V`, `perlin3V` | the value alone | 16, 27 |
| `simplex2`, `simplex3`, `simplex4` | `Sample` | 26, 47, 85 |
| `worley2`, `worley3` | `Cell{f1 f2 ax ay az bx by bz}` | 100, 225 |
| `worley2V`, `worley3V`, `worley4V` | `Pair{a b}`, the two distances | 85, 205, not measured |
| `worley4(seed, x, y, z, w, rank)` | `Sample` for the nearest (0) or second (1) site | 450 |
| `firstSite(cell)`, `secondSite(cell)`, `wall(cell)` | `Sample` for f1, f2 or f2 - f1 | |
| `fractal(octaves)` | the default `Fractal{basis kind octaves lacunarity gain}` | |
| `fractal2(seed, x, y, spec)`, `fractal3`, `fractal4` | `Sample` | 360 for four octaves in 3D |
| `fbm2(seed, x, y, octaves)`, `fbm3`, `ridged2`, `fractal2V`, `fractal3V` | the value alone | 100 and 155 for four octaves |
| `warp2`, `pullback2`, `warp3`, `warp4`, `warped`, `pullback` | domain warps and their Jacobians | |
| `curl2(…)`, `curl3(…)` | `Point`, a flow without sources | 29, 91 |
| `hash1(seed, i)`, `hash2(seed, x, y)` | 0 up to 1 | |
| `value2Tile(seed, u, v, px, py)`, `fbm2Tile(seed, u, v, tile)`, `worley2Tile` | noise that repeats over the unit square | 150 for `fbm2Tile`, 130 for `worley2Tile` |
| `wiggling(hz, amplitude)`, `wiggle(seed, w, t)`, `wiggleSample` | After Effects' wiggle | 30 |
| `layer`, `placement`, `detail`, `tone`, `evolution`, `prepare(…)` | a prepared fractal noise layer | once per frame |
| `grey(prepared, x, y)`, `greyV` | `Grey{value x y}` | 220 still, 345 evolving, 940 with spline knots |

### color

```text
channel(x) clean(c) luma(c) isolum(c, target)
toSignal(t: Transfer, x) toLinear(t, x) toSignalRgb(t, c) toLinearRgb(t, c)
Transfer { Linear Srgb Rec709 Gamma22 Gamma24 Pq Hlg }
Primaries { Rec709 Srgb DisplayP3 Rec2020 AcesAP0 AcesAP1 }
conversion(source, target) -> u64[9]   toXyz(p)  fromXyz(p)  whiteBalance(kelvin, tint)
transform(matrix, c) -> Rgb   times(a, b)  inverse(m)  bradford(a, b)  planckian(kelvin)
exposure(c, stops)  liftGammaGain(c, lift, gamma, gain)
levels() applyLevels(l, c)   perceptual() applyPerceptual(p, c)   oklab(c) fromOklab(lab)
checkCurve(points) -> CurveError   curve(points) -> u64[]   sampleCurve(nodes, x)  applyCurve(nodes, c)
checkCube(text) -> CubeError   cube(text) -> u64[]   cubeTitle(text)
readCube(text, maxSide, mut out: vector) -> CubeError   sampleCube(lut, c, Interpolation)
number(text, start, stop) -> Number{value ok}
```

`encode`, `decode`, `srgb`, `mix`, `knee` and `finite` are unchanged. Times in nanoseconds per color: `transform` 9, `sampleCurve` 9 per channel, `sampleCube` 15 tetrahedral and 27 trilinear, `exposure` 34, `toSignal` with PQ 71 per channel, `applyPerceptual` 160, `applyLevels` with a gamma 170. Parsing a 33-point cube takes 3.8 ms.

### space

A matrix is 16 doubles in column order. A function that builds a buffer returns an empty one where upstream returns `None`, so test `.len == 0`.

```text
identity() affine(x, y, z, origin) product(a, b) point(m, p) direction(m, v) transposed(m, v)
column(m, i) origin(m) apply(m, Quad) facing(forward, down) euler(degrees) rotation(orientation, turns)
layers(count)  setLayer(mut path, i, POSITION | ANCHOR | SCALE | ORIENTATION | ROTATION, v)
world(parent, path, i, eye)  worldInto(…, mut out) -> bool  worldChain(path, eye)
defaultCamera(width, height)  camera(eye, zoom, orientation, turns, width, height)
cameraAt(eye, target, zoom, orientation, turns, width, height)  project(camera, p) -> Spot{x y ok}
lensFromFocal(span, focal, film)  lensFromZoom  lensFromAngle -> Lens{zoom focal film angle ok}
projectLayer(camera, matrix, Rect{x y w h}) -> 38 words: TO_PICTURE, TO_LAYER, CORNERS, CORNER_COUNT, DEPTH
map(h, at, x, y) -> Spot   backToFront(depths, mut order)   quadToRect(corners, Rect) -> u64[9]
```

Sample a projected layer with `map(layer, space.TO_LAYER, x, y)`, which takes 5 ns. `projectLayer` takes 265 ns.

### linalg

A matrix is its row count, its column count, then doubles in row order. Solvers fill buffers sized by the caller and return a `Problem`; `reason(problem)` puts it in words.

```text
matrix(rows, cols) eye(n) diagonal(d) get(m, r, c) put(mut m, r, c, v)
product productT apply applyT plus minus scaled transposed trace maxAbs frobenius dot norm
solve(a, b, mut x) solveMatrix invert determinant factorLu solveLu solveLuMatrix
band(n, half) addBand bandAt solveBand solveBandMatrix factorBand solveBandFactored
factorQr solveQr svd(a, mut u, mut s, mut v) rank pseudoinverse leastSquares(a, b, rcond, mut x)
eigen(a, mut values, mut vectors) solveDamped levenbergStep nonNegative(a, b, most, mut x)
minimize(objective, data, lower, upper, options(), mut x, mut gradient) -> Minimum
    objective: scoped fn(data: u64[], x: u64[], mut gradient: u64[]) -> f64
ratio(top, bottom) parseRatio(text) limitDenominator(a, most) -> Result<Ratio>
ratioSum ratioDifference ratioProduct ratioQuotient ratioCompare ratioRound ratioText …
fract01 remap remapClamped lerp clampFinite
```

### decimal

Decimal text for doubles, exact both ways. `color.number` and `meshio.decimal` use it.

```text
write(x) -> string                       the shortest text, as Python's repr spells it
read(text, start, stop) -> Number{value ok}   the nearest double, ties to even
shortest(x) -> Shortest{digits point}    0.d1d2… times 10^point, for a finite x that is not zero
finite(x)
```

`read` checks the shape. It takes a leading `+`, `.5` and `3.`, which JSON does not. Too large gives infinity, and `-0` gives negative zero.

| Doubles | `write` | `read` |
| --- | --- | --- |
| Up to 15 digits | 106 ns | 34 ns |
| 0 to 1000, about 17 digits | 202 ns | 60 ns |
| Any exponent | 1,322 ns | 504 ns |

`tests/decimalrepr.py` compares 200,000 doubles with `repr`, over 20,000 of them subnormal, and 60,000 other texts with `float`, including exact halfway cases. All are identical. The Python file cannot be called `decimal.py`, because it would hide Python's own module from the other checks in `tests/`.

### L-BFGS-B speed

`minimize` keeps the products of steps and gradient changes between iterations. Upstream rebuilds all of them each time. The products that contain theta change in every iteration, so they are still summed, several at a time and in the same order. The results are therefore bit-identical to the first version. This was checked on the runs of `tests/linalg.vel`, `solvefit`, `solvedirect` and `solveground`, and on staggered jumps at 24, 50, 60 and 120 fps.

| What | Before | After |
| --- | --- | --- |
| `solvedirect.reconstruct`, 79 frames | 716 µs a frame | 251 µs |
| `solveground.plant`, 121 frames at 60 fps | 2,070 µs a frame | 930 µs |
| `solveground.plant`, 241 frames at 120 fps | 6,540 µs a frame | 2,820 µs |

`tests/solvefloor.vel` does not call the optimizer.

## Differences

- **Everything runs in `f64`.** Upstream's noise runs in `f32`. `tests/noise.py` repeats upstream's `f32` steps in Python and compares 300 points. The integer hashes and the lattice values match bit for bit, including upstream's pinned hashes. The table gives the largest difference in the rest.

| Noise | Value | Slope |
| --- | --- | --- |
| Value, 2 to 4 dimensions | 9.2e-7 | 2.4e-6 |
| Perlin, 2 to 4 dimensions | 7.5e-7 | 2.4e-6 |
| Simplex, 2 to 4 dimensions | 2.3e-7 | 1.6e-6 |
| Worley | 7.4e-8 | 1.1e-7 |
| Four-octave sum in 3D | 3.6e-7 | 3.1e-6 |
| Curl in 3D | 2.5e-6 | |
| Tiling sum | 2.8e-7 | |
| Wiggle, amplitude 20 | 1.4e-5 | 3.1e-5 |
| After Effects fractal noise | 1.1e-5 | 2.1e-5 |

- **Noise constants are exact.** Upstream rounds √½, √⅓ and the simplex skews to `f32`. That is part of the differences above. Coordinates such as 0.3 are not rounded to `f32` first either.
- **Color, space.** Upstream already computes these in `f64` and rounds what it stores to `f32`. Vela skips that rounding, which is at most 6e-8 of a value at each step. This was not measured separately. Exact screen positions in upstream's space tests are checked within 1e-9.
- **Color errors.** `curve` and `cube` stop the program with the knot or line. Call `checkCurve` or `checkCube` first to handle a bad file.
- **Cube numbers.** `color.number` gives the double nearest to the text, where upstream gives the nearest `f32`. It refuses what does not fit an `f32`.
- **Shapes.** `product`, `apply`, `dot` and the other basic operations stop the program when two shapes do not fit, where upstream returns an error. Solvers return `Problem.Shape`.
- **L-BFGS-B.** The objective is a callback. A closure cannot capture a buffer, so its numbers arrive through `data`.
- **Space.** A lens angle so small that its tangent is zero gives no lens. Vela stops at a division by zero, where upstream gets infinity.

## Requests

- **num:** `exp2`, `cbrt` and a copy-sign function. `color` has private versions as `exp2`, `cbrt` and `signOf`.
- **projectdocnum:** it can use `decimal` in place of its own copy. Its agent has been told.

No change is needed for this work package to be complete.

## Language gaps

- **A name cannot stand for one of two buffers.** Code that picks a parent matrix or its turned copy must be split into two calls.

```vela
fn pick(a: u64[], b: u64[], first: bool) -> u64 {
    x = a                                // [buffer_copy] buffers cannot be copied, pass a loan or move an owner
    if !first { x = b }
    return x[0]
}
```

- **Inlining goes one level deep.** A small `u64` helper that calls another small helper stays a call. Flattening the helpers of `perlin4` took it from 240 to 130 ns, and `perlin2` from 36 to 21 ns. The compiler gives no diagnostic.
- **`.len` needs a name.** `arg(1).len` gives `[syntax_error] Vela reads .len from a named value. Assign the part before it to a local first`.
