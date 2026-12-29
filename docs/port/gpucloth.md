# Tracked grids, folded sheets and printed cloth

## Coverage

| Bloodshot source | Velashot |
| --- | --- |
| `stage/effects/surface_grid.blood` | Existing CPU validation, interpolation and camera transforms. With `--gpu`, the result supplies a face map and texture coordinates to Metal. |
| `src/mac/shaders/fx_surface.metal.inc` | GPU filtering, cloth displacement, light, sheen, occlusion, relief and all four print finishes. Edge ownership and depth comparisons stay on the CPU. |

This covers drawing tracked surfaces. The physical cloth simulation is separate.

## Functions

Films still call `effect.addGrid`, `effect.addFolded` or `effect.addCloth`, then use `effect.surfaceGridFx`, optional `effect.finishPrint` and `effect.surfaceCamera`, and `effect.runWith`. No public signature changes.

`effect.surfaceGpu` works from the posed points, without reading the plate. It visits triangles in the order of the CPU renderer. A later face wins when its depth plus 0.00000003 reaches the previous depth. A back face can hide a front face. A zero in the face map means the result there is transparent.

`gpueffect.surface` binds the original plate and duplicates it on the GPU before writing. A guarded film uses `gpucanvas`. An unguarded call keeps its original CPU pixels until the result is available. If a command fails, the normal effect fallback or film replay takes over.

| Buffer | Contents |
| --- | --- |
| 131 | Copy of the source plate |
| 133 | Effect record and the values of `effect.clothNumbers` with local field offsets |
| 140 | Winning face at each pixel |
| 141 | Three homogeneous texture coordinates and their gradients per face, with 48 fractional bits |
| 142 | Coarse fields and packed fine samples of the active one or two poses |

## Differences

Metal processes one 2 × 2 block per thread. Each visible face supplies all four samples for derivatives, including neighbours across an edge. Only the winning face writes each output pixel. The shader generator translates `effect.fabricQuad`, `effect.printed` and their helpers from the CPU code.

The original GPU experiment lost fractions of a texel on sharp, nearly black parts of foil, where the shader takes a square root. The sampler now carries the division residual, computes offsets relative to a whole texel and uses the displacement directly for derivatives.

The CPU remains the default. The current GPU threshold is 65,536 pixels unless the GPU already holds the plate in a guarded frame. A plate beyond the 32-bit buffer range or a projected face too steep for fixed-point coordinates stays on the CPU. No Mac timings yet.

## Checks

On Apple Silicon run `./velashot test gpucloth effect gpueffect`, check the output for skips and run `python3 native/mac/shaders/farcalls.py`. The cloth test renders each pair in memory, checks for actual GPU work and compares all four encoded channels. It exercises folded cloth, plain sheets, mixed poses, camera motion, print finishes, back faces, shared edges and depths that round to the same float. A separate process forces a GPU failure and checks exact CPU recovery.

On Linux, a portable C++ check compared the shader arithmetic with double precision on 353 × 201, 1920 × 1080 and 4096 × 71 images. The largest encoded difference was 1 and the largest mean was below 0.0013. A separate rasterization check covered 350 randomized overlapping grids and both close depth cases. The [Mac run](gpu2d.md#mac-validation) also passed the Metal comparisons and CPU recovery checks.

## Requests

Run the staged checks on Apple Silicon and measure the cost of the CPU face map and upload when choosing the threshold.

## Language gaps

None found.
